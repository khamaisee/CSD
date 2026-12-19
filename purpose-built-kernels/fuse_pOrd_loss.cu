/*
 * fused_probe_loss / fused_distillation_loss — Fused masked multi-layer distillation loss (L2, L1, SmoothL1).
 *
 * In model.py, we normally compute this loss by pulling out the teacher and student
 * tokens from each layer, stacking them into big temporary FP32 tensors, running
 * separate PyTorch ops for the loss and mask, and then throwing those stacked tensors
 * away. We don't need to build and throw away all those extra copies—this file replaces
 * that work with two GPU kernels that read directly from the original FP16 layers and
 * compute both the loss and gradients in one pass.
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,  \
                    cudaGetErrorString(err));                                 \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

constexpr int MAX_LAYERS = 64;

struct LayerPtrs {
    const __half* ptrs[MAX_LAYERS];
};

enum LossType : int {
    LOSS_L2 = 0,
    LOSS_L1 = 1,
    LOSS_L1_SMOOTH = 2,
};

struct L2 {
    __device__ __forceinline__ void eval(float diff, float* out_grad, float* thrd_loss, float scale) {
        *thrd_loss += diff * diff;
        *out_grad = 2.0f * scale * diff;
    }
};

struct L1 {
    __device__ __forceinline__ void eval(float diff, float* out_grad, float* thrd_loss, float scale) {
        *thrd_loss += fabsf(diff);
        *out_grad = scale * ((x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f));
    }
};

struct L1Smooth {
    float beta;
    float inv_beta;
    float half_beta;
    float half_inv_beta;

    L1Smooth(float _beta) : beta(_beta) {
        inv_beta = 1.0f / beta;
        half_beta = 0.5f * beta;
        half_inv_beta = 0.5f * inv_beta;
    }

    __device__ __forceinline__ void eval(float diff, float* out_grad, float* thrd_loss, float scale) {
        float abs_diff = fabsf(diff);
        if (abs_diff < beta) {
            *thrd_loss += diff * diff * half_inv_beta;
            *out_grad = scale * diff * inv_beta;
        } else {
            *thrd_loss += abs_diff - half_beta;
            *out_grad = scale * ((x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f));
        }
    }
};

__global__ void count_valid_mask(
    int* __restrict__ d_denom,
    const int64_t* __restrict__ mask,
    int total_elems
) {
    int local_sum = 0;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    for (int i = tid; i < total_elems; i += stride) {
        local_sum += (mask[i] != 0) ? 1 : 0;
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_down_sync(0xffffffffu, local_sum, offset);
    }

    if ((threadIdx.x & 31) == 0 && local_sum > 0) {
        atomicAdd(d_denom, local_sum);
    }
}

template <typename LossPolicy>
__global__ void fuse_loss(
    float* __restrict__ buf_grad, float* __restrict__ d_total_loss,
    LayerPtrs ref_Lptrs, LayerPtrs stu_Lptrs,
    const int64_t* __restrict__ ref_tok_pos, const int64_t* __restrict__ stu_tok_pos,
    const int64_t* __restrict__ mask, const int* __restrict__ d_denom,
    const float* __restrict__ w_L, float factor,
    int B, int S, int D,
    int64_t ref_stride_b, int64_t ref_stride_tok,
    int64_t stu_stride_b, int64_t stu_stride_tok,
    LossPolicy op
) {
    const int l = blockIdx.x;
    const int b = blockIdx.y;
    const int s = blockIdx.z;

    const int64_t bs_idx = (int64_t)b * S + s;
    float* grad_out = buf_grad + (((int64_t)l * B + b) * S + s) * D;

    const int denom = *d_denom;
    if (denom == 0 || mask[bs_idx] == 0) {
        for (int idx = threadIdx.x; idx < D; idx += blockDim.x) {
            grad_out[idx] = 0.0f;
        }
        return;
    }

    const int64_t t_tea = ref_tok_pos[bs_idx];
    const int64_t t_stu = stu_tok_pos[bs_idx];

    const __half* __restrict__ tea_tok =
        ref_Lptrs.ptrs[l] + (int64_t)b * ref_stride_b + t_tea * ref_stride_tok;
    const __half* __restrict__ stu_tok =
        stu_Lptrs.ptrs[l] + (int64_t)b * stu_stride_b + t_stu * stu_stride_tok;

    const float scale = (factor * w_L[l]) / ((float)D * (float)denom);

    float thrd_loss = 0.0f;
    for (int idx = threadIdx.x; idx < D; idx += blockDim.x) {
        float diff = __half2float(stu_tok[idx]) - __half2float(tea_tok[idx]);
        float elem_grad;
        op.eval(diff, &elem_grad, &thrd_loss, scale);
        grad_out[idx] = elem_grad;
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        thrd_loss += __shfl_down_sync(0xffffffffu, thrd_loss, offset);
    }

    if ((threadIdx.x & 31) == 0) {
        atomicAdd(d_total_loss, scale * thrd_loss);
    }
}

void launch_fused_loss(
    float* buf_grad,
    float* d_total_loss,
    int* d_denom,
    const LayerPtrs& ref_Lptrs,
    const LayerPtrs& stu_Lptrs,
    const int64_t* ref_tok_pos,
    const int64_t* stu_tok_pos,
    const int64_t* mask,
    const float* w_L,
    int L,
    int B,
    int S,
    int D,
    int64_t ref_stride_b,
    int64_t ref_stride_tok,
    int64_t stu_stride_b,
    int64_t stu_stride_tok,
    float factor,
    int loss_type,
    float beta = 1.0f,
    cudaStream_t stream = 0
) {
    if (L <= 0 || B <= 0 || S <= 0 || D <= 0) {
        return;
    }
    if (loss_type != LOSS_L2 && loss_type != LOSS_L1 && loss_type != LOSS_L1_SMOOTH) {
        fprintf(stderr, "Unknown loss_type: %d\n", loss_type);
        return;
    }
    if (loss_type == LOSS_L1_SMOOTH && beta < 0.0f) {
        fprintf(stderr, "beta must be >= 0 for LOSS_L1_SMOOTH, got %f\n", beta);
        return;
    }

    CUDA_CHECK(cudaMemsetAsync(d_total_loss, 0, sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(d_denom, 0, sizeof(int), stream));

    constexpr int kThreads = 128;  // must be a multiple of 32
    const int total_mask = B * S;
    int count_blocks = (total_mask + kThreads - 1) / kThreads;
    if (count_blocks > 32) count_blocks = 32;

    count_valid_mask<<<count_blocks, kThreads, 0, stream>>>(d_denom, mask, total_mask);
    CUDA_CHECK(cudaGetLastError());

    dim3 grid(L, B, S);

    if (loss_type == LOSS_L2) {
        fuse_loss<<<grid, kThreads, 0, stream>>>(
            buf_grad,
            d_total_loss,
            ref_Lptrs,
            stu_Lptrs,
            ref_tok_pos,
            stu_tok_pos,
            mask,
            d_denom,
            w_L,
            factor,
            B,
            S,
            D,
            ref_stride_b,
            ref_stride_tok,
            stu_stride_b,
            stu_stride_tok,
            L2{}
        );
    } 
    else if (loss_type == LOSS_L1 || beta == 0) {
        fuse_loss<<<grid, kThreads, 0, stream>>>(
            buf_grad,
            d_total_loss,
            ref_Lptrs,
            stu_Lptrs,
            ref_tok_pos,
            stu_tok_pos,
            mask,
            d_denom,
            w_L,
            factor,
            B,
            S,
            D,
            ref_stride_b,
            ref_stride_tok,
            stu_stride_b,
            stu_stride_tok,
            L1{}
        );
    }
    else {
        fuse_loss<<<grid, kThreads, 0, stream>>>(
            buf_grad,
            d_total_loss,
            ref_Lptrs,
            stu_Lptrs,
            ref_tok_pos,
            stu_tok_pos,
            mask,
            d_denom,
            w_L,
            factor,
            B,
            S,
            D,
            ref_stride_b,
            ref_stride_tok,
            stu_stride_b,
            stu_stride_tok,
            L1Smooth(beta)
        );
    }

    CUDA_CHECK(cudaGetLastError());
}