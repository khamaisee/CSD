import transformers
from transformers import AutoModelForCausalLM
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Optional
from peft import get_peft_model
from safetensors.torch import load_file

try:
    from transformers.cache_utils import Cache, DynamicCache
except ImportError:
    Cache = None
    DynamicCache = None


@dataclass
class ModelArguments:
    model_name_or_path: str = field(default="mistralai/Mistral-7B-Instruct-v0.2")
    separate_decoder_name: str = field(default="")
    lora_r: int = field(default=128, metadata={"help": "lora rank"})
    lora_dropout: float = field(default=0.05, metadata={"help": "lora dropout"})
    full_precision: bool = field(default=True, metadata={"help": "whether use int4 for the base model"})
    train: bool = field(
        default=True,
        metadata={"help": "if true, the model ckpt will be initialized for training; else, it's for inference"},
    )
    lora_init: bool = field(
        default=False,
        metadata={"help": "True: Use zero and gaussian initialization; False: Load adapters from LoftQ in HF hub."},
    )
    token: Optional[str] = field(
        default=None,
        metadata={"help": "HF token to access private models, e.g., meta-llama"},
    )
    adapter_name_or_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the LoRA adapter. Used in evaluation or resuming from the checkpoint."},
    )
    lora_alpha: int = field(
        default=16,
        metadata={"help": "LoftQ does not require this config. Used for QLoRA."},
    )
    ckpt_dir: Optional[str] = field(default=None, metadata={"help": "checkpoint dir for inference."})


@dataclass
class DataArguments:
    data_name: str = field(default=None, metadata={"help": "Path to the training data."})
    debug_data: bool = field(default=False, metadata={"help": "Enable debug dataset to quickly verify training"})
    batch_size: int = field(default=1, metadata={"help": "batch size during inference"})


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(
        default=28000,
        metadata={"help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."},
    )
    restore_from: str = field(
        default="",
        metadata={"help": "The checkpoint that should be restored from for fine-tuning"},
    )
    per_device_train_batch_size: int = field(default=1)
    per_device_eval_batch_size: int = field(default=1)
    expt_name: str = field(default="default", metadata={"help": "Experiment name"})
    icot_train_path: str = field(
        default="/users/k24020023/efficient_cot/icae/code/coconut/icot_gsm8k/train.txt",
        metadata={"help": "The training data path"},
    )
    num_latent: int = field(default=5, metadata={"help": "The number of latent for training or inference."})
    use_lora: bool = field(default=True, metadata={"help": "Use lora or not."})
    greedy: bool = field(default=False, metadata={"help": "Greedy decoding during inference."})
    exp_mode: bool = field(default=False, metadata={"help": "Use partial number of data. for debugging."})
    exp_data_num: int = field(default=10000, metadata={"help": "The number of data used in exp mode"})
    use_prj: bool = field(default=False, metadata={"help": "Use a prj module after the llm for latent generation."})
    prj_dim: int = field(default=2048, metadata={"help": "The hidden dim of the projection module."})
    prj_dropout: float = field(default=0.0, metadata={"help": "Dropout ratio of the projection module."})
    prj_no_ln: bool = field(default=False, metadata={"help": "Remove the Layer Norm layer for the projection module."})
    distill_loss_div_std: bool = field(
        default=False, metadata={"help": "Divide the distillation loss by a std for normalisation."}
    )
    distill_loss_type: str = field(
        default="smooth_l1", metadata={"help": "Specify the distillation loss. Use smoothL1 by default."}
    )
    distill_loss_factor: float = field(default=1.0, metadata={"help": "A multiplier of the distillation loss."})
    ref_loss_factor: float = field(default=1.0, metadata={"help": "A multiplier of the teacher CE loss."})
    inf_latent_iterations: int = field(default=1, metadata={"help": ""})
    inf_num_iterations: int = field(default=5, metadata={"help": "Run multiple times during inference"})
    remove_eos: bool = field(default=False, metadata={"help": "Do not add <eos> as a delimiter to split QA."})
    print_ref_model_stats: bool = field(default=False, metadata={"help": "Print some stats for the teacher task."})
    include_last_cot: bool = field(default=False, metadata={"help": "Include the last CoT step in the training data."})
    fix_attn_mask: bool = field(default=False, metadata={"help": "Correct a bug about attention mask."})
    log_full: bool = field(default=False, metadata={"help": "Log all losses."})
    print_loss: bool = field(default=False)
    max_token_num: int = field(default=1000, metadata={"help": "Limit the longest data to avoid OOM."})
    # CSD: per-step probe alignment
    use_probe: bool = field(
        default=True, metadata={"help": "Add the per-step probe loss (student probes vs teacher <eost>)."}
    )
    probe_loss_factor: float = field(default=1.0, metadata={"help": "A multiplier of the probe loss."})
    probe_layer_weights: str = field(
        default="uniform",
        metadata={"help": "'uniform', 'linear', or a comma-separated list with one weight per hidden-state layer."},
    )
    mask_latent_pads: bool = field(
        default=True, metadata={"help": "Latents do not attend to the question's left padding (CODI: they do)."}
    )
    probe_prj: bool = field(
        default=False,
        metadata={"help": "Pass the student probe states through one Linear per layer (identity init) before comparing."},
    )
    max_hours: float = field(
        default=0, metadata={"help": "Stop and save a checkpoint after this many hours (0 = no limit)."}
    )


def make_layer_weights(spec: str, n_layers: int) -> torch.Tensor:
    """Fixed per-layer weights for the probe loss, normalised to sum to 1."""
    if spec == "uniform":
        w = torch.ones(n_layers, dtype=torch.float32)
    elif spec == "linear":
        w = torch.arange(1, n_layers + 1, dtype=torch.float32)
    else:
        w = torch.tensor([float(x) for x in spec.split(",")], dtype=torch.float32)
        if len(w) != n_layers:
            raise ValueError(f"probe_layer_weights has {len(w)} values, the model has {n_layers} hidden-state layers")
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError("probe_layer_weights must be >= 0 and not all 0")
    return w / w.sum()


def print_trainable_parameters(model: nn.Module):
    trainable_parameters = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_parameters += param.numel()
    pct = 100.0 * trainable_parameters / all_param if all_param > 0 else 0.0
    print(f"trainable params: {trainable_parameters} || all params: {all_param} || trainable%: {pct:.4f}")


def freeze_model(model: nn.Module):
    for _, param in model.named_parameters():
        param.requires_grad = False


class CSD(nn.Module):
    def __init__(self, model_args: ModelArguments, training_args: TrainingArguments, lora_config=None):
        super().__init__()
        self.model_args = model_args
        self.training_args = training_args
        self.model_name = model_args.model_name_or_path

        # Keep fp32 master weights when HF Trainer AMP (--fp16 True) is enabled;
        # otherwise fall back to bf16 or fp16 (legacy T4 behavior).
        if training_args.bf16:
            load_dtype = torch.bfloat16
        elif training_args.fp16:
            load_dtype = torch.float32
        else:
            load_dtype = torch.float16

        load_kwargs = dict(
            torch_dtype=load_dtype,
            token=model_args.token,
            cache_dir=training_args.cache_dir,
        )
        if not model_args.full_precision:
            load_kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16 if training_args.bf16 else torch.float16,
                bnb_4bit_use_double_quant=False,
                bnb_4bit_quant_type="nf4",
            )

        self.codi = AutoModelForCausalLM.from_pretrained(self.model_name, **load_kwargs)

        ori_vocab_size = self.codi.config.vocab_size
        self.training = self.model_args.train

        # Special tokens to enclose the latent embeddings
        self.pad_token_id = ori_vocab_size
        self.bot_id = ori_vocab_size + 1
        self.eot_id = ori_vocab_size + 2
        self.eost_id = ori_vocab_size + 3  # <eost>: end-of-step token

        self.codi.resize_token_embeddings(ori_vocab_size + 4)

        self.dim = self.codi.config.hidden_size
        self.num_latent = training_args.num_latent
        self.mask_latent_pads = training_args.mask_latent_pads

        # CSD probes
        self.use_probe = training_args.use_probe
        self.probe_loss_factor = training_args.probe_loss_factor
        n_hidden = self.codi.config.num_hidden_layers + 1
        self.register_buffer(
            "probe_layer_w",
            make_layer_weights(training_args.probe_layer_weights, n_hidden),
            persistent=False,
        )
        self.probe_prj = None
        if training_args.probe_prj:
            self.probe_prj = nn.ModuleList([nn.Linear(self.dim, self.dim) for _ in range(n_hidden)])
            for lin in self.probe_prj:
                nn.init.eye_(lin.weight)
                nn.init.zeros_(lin.bias)

        # LoRA
        if training_args.use_lora:
            if lora_config is None:
                raise ValueError("use_lora=True requires a valid lora_config.")
            self.codi = get_peft_model(self.codi, lora_config)

        # Projection layer
        self.use_prj = training_args.use_prj
        self.prj_no_ln = training_args.prj_no_ln
        if training_args.use_prj:
            self.prj = nn.Sequential(
                nn.Dropout(training_args.prj_dropout),
                nn.Linear(self.dim, training_args.prj_dim),
                nn.GELU(),
                nn.Linear(training_args.prj_dim, self.dim),
            )
            if not self.prj_no_ln:
                self.prj.add_module("ln", nn.LayerNorm(self.dim))

        # Losses
        self.ref_loss_factor = training_args.ref_loss_factor
        self.loss_fct = nn.CrossEntropyLoss(ignore_index=-100)

        self.distill_loss_div_std = training_args.distill_loss_div_std
        self.distill_loss_type = training_args.distill_loss_type
        self.distill_loss_factor = training_args.distill_loss_factor
        if self.distill_loss_type not in ("smooth_l1", "l2"):
            raise NotImplementedError(f"Unsupported distill_loss_type: {self.distill_loss_type}")

        self.fix_attn_mask = training_args.fix_attn_mask

        if self.training:
            self.init()

    @property
    def _base_lm(self):
        return self.codi.get_base_model() if hasattr(self.codi, "get_base_model") else self.codi

    @property
    def backbone(self):
        # Transformer body (e.g. GPT2Model / LlamaModel) with LoRA active; skips lm_head
        return self._base_lm.base_model

    @property
    def embd(self):
        return self._base_lm.get_input_embeddings()

    def get_embd(self, model=None, model_name=None):
        """Backward-compatible helper."""
        if model is None:
            return self.embd
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        return base.get_input_embeddings()

    def init(self):
        print_trainable_parameters(self)
        if self.training_args.restore_from:
            print(f"Loading from the pretrained checkpoint: {self.training_args.restore_from}...")
            state_dict = load_file(self.training_args.restore_from)
            self.load_state_dict(state_dict)
            print(f"Finished loading from {self.training_args.restore_from}")

    def probe_pass(self, past_key_values, encoder_attention_mask, enc_len):
        """Run K = num_latent read-only probe tokens on top of [question | latents]."""
        B = encoder_attention_mask.size(0)
        K = self.num_latent
        dev = encoder_attention_mask.device
        past_len = enc_len + K

        eost_id = torch.tensor([[self.eost_id]], dtype=torch.long, device=dev)
        embds = self.embd(eost_id).expand(B, K, -1)

        k = torch.arange(K, device=dev)
        allow = torch.zeros(B, K, past_len + K, dtype=torch.bool, device=dev)
        allow[:, :, :enc_len] = encoder_attention_mask.bool().unsqueeze(1)
        allow[:, :, enc_len:past_len] = (k.unsqueeze(0) <= k.unsqueeze(1)).unsqueeze(0)
        allow[:, k, past_len + k] = True

        # Match mask dtype to active autocast or embedding dtype (required by SDPA)
        mask_dtype = (
            torch.get_autocast_dtype("cuda")
            if dev.type == "cuda" and torch.is_autocast_enabled("cuda")
            else embds.dtype
        )
        mask = torch.zeros(allow.shape, dtype=mask_dtype, device=dev)
        mask.masked_fill_(~allow, torch.finfo(mask_dtype).min)
        mask = mask.unsqueeze(1)  # [B, 1, K, past_len + K]

        position_ids = (enc_len + 1 + k).unsqueeze(0).expand(B, -1)

        # Protect against in-place mutation if past_key_values is a DynamicCache
        if DynamicCache is not None:
            if Cache is not None and isinstance(past_key_values, Cache):
                kv_for_probe = DynamicCache.from_legacy_cache(past_key_values.to_legacy_cache())
            elif isinstance(past_key_values, tuple):
                kv_for_probe = DynamicCache.from_legacy_cache(past_key_values)
            else:
                kv_for_probe = past_key_values
        else:
            kv_for_probe = past_key_values

        out = self.backbone(
            inputs_embeds=embds,
            past_key_values=kv_for_probe,
            attention_mask=mask,
            position_ids=position_ids,
            use_cache=True,
            output_hidden_states=True,
        )
        return out.hidden_states

    def probe_loss(self, probe_hidden, ref_hidden, eost_positions, eost_mask):
        """Vectorized weighted per-layer distance between probe k and teacher's k-th <eost>."""
        S = eost_positions.size(1)
        if S == 0:
            return probe_hidden[0].new_zeros((), dtype=torch.float32)

        if self.probe_prj is not None:
            stu = torch.stack(
                [proj(h[:, :S].to(proj.weight.dtype)).float() for proj, h in zip(self.probe_prj, probe_hidden)],
                dim=0,
            )
        else:
            stu = torch.stack([h[:, :S] for h in probe_hidden], dim=0).float()

        L = stu.size(0)
        idx = eost_positions.view(1, -1, S, 1).expand(L, -1, -1, self.dim)
        tea = torch.stack(ref_hidden, dim=0).detach().gather(2, idx).float()

        if self.distill_loss_type == "smooth_l1":
            d = F.smooth_l1_loss(stu, tea, reduction="none").mean(dim=-1)  # [L, B, S]
        else:
            d = F.mse_loss(stu, tea, reduction="none").mean(dim=-1)

        m = eost_mask.float()  # [B, S]
        denom = m.sum().clamp_min(1.0)
        per_layer = (d * m.unsqueeze(0)).sum(dim=(1, 2)) / denom  # [L]

        if self.distill_loss_div_std:
            m_3d = m.view(1, -1, S, 1)
            n_elem = (m.sum() * self.dim).clamp_min(2.0)
            mean = (tea * m_3d).sum(dim=(1, 2, 3), keepdim=True) / n_elem
            var = (((tea - mean) ** 2) * m_3d).sum(dim=(1, 2, 3)) / (n_elem - 1.0)
            std = var.clamp_min(1e-12).sqrt()
            per_layer = per_layer / (std * std if self.distill_loss_type == "l2" else std)

        weights = self.probe_layer_w.to(dtype=per_layer.dtype, device=per_layer.device)
        return (weights * per_layer).sum()

    def forward(
        self,
        encoder_input_ids: torch.LongTensor = None,
        decoder_input_ids: torch.LongTensor = None,
        ref_input_ids: torch.LongTensor = None,
        labels: Optional[torch.LongTensor] = None,
        encoder_attention_mask: Optional[torch.LongTensor] = None,
        ref_answer_position: Optional[torch.LongTensor] = None,
        model_answer_position: Optional[torch.LongTensor] = None,
        ref_attention_mask: Optional[torch.LongTensor] = None,
        ref_labels: torch.LongTensor = None,
        eost_positions: Optional[torch.LongTensor] = None,
        eost_mask: Optional[torch.LongTensor] = None,
        step: int = None,
        step_ratio: float = None,
    ):
        if not self.fix_attn_mask:
            ref_attention_mask = None

        B, enc_len = encoder_input_ids.shape
        dev = encoder_input_ids.device

        # 1. Encode question (backbone only: no lm_head, no all-layer hidden states)
        enc_out = self.backbone(
            input_ids=encoder_input_ids,
            attention_mask=encoder_attention_mask,
            past_key_values=DynamicCache() if DynamicCache is not None else None,
            use_cache=True,
            output_hidden_states=False,
        )
        past_key_values = enc_out.past_key_values
        latent_embd = enc_out.last_hidden_state[:, -1:, :]
        if self.use_prj:
            latent_embd = self.prj(latent_embd)

        # 2. Single teacher forward pass (reused for ref CE + detached distill/probe targets)
        ref_outputs = self.codi(
            input_ids=ref_input_ids,
            attention_mask=ref_attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )

        # Normalize position definitions
        if "llama" in self.model_name.lower() or "qwen" in self.model_name.lower():
            model_answer_position = model_answer_position + 1
            ref_answer_position = ref_answer_position + 1

        if self.training_args.print_ref_model_stats:
            with torch.no_grad():
                ref_probs = F.softmax(ref_outputs.logits.float(), dim=-1)
                in_pos = (ref_answer_position - 1).view(-1, 1, 1).expand(-1, 1, ref_probs.size(-1))
                probs_at_pos = ref_probs.gather(1, in_pos)
                tgt = ref_input_ids.gather(1, ref_answer_position.unsqueeze(1)).unsqueeze(1)
                print(f"stage0: mean of the prob of the target token: {probs_at_pos.gather(2, tgt).mean().item():.4f}")

        model_answer_position = model_answer_position - 1
        ref_answer_position = ref_answer_position - 1

        # Pre-allocate full latent mask once to avoid torch.cat inside the loop
        full_latent_mask = None
        if self.mask_latent_pads and self.num_latent > 0:
            full_latent_mask = torch.cat(
                [encoder_attention_mask, torch.ones((B, self.num_latent), dtype=encoder_attention_mask.dtype, device=dev)],
                dim=1,
            )

        # 3. Implicit CoT generation loop (backbone only)
        for i in range(self.num_latent):
            latent_mask = full_latent_mask[:, : enc_len + i + 1] if full_latent_mask is not None else None
            lat_out = self.backbone(
                inputs_embeds=latent_embd,
                past_key_values=past_key_values,
                attention_mask=latent_mask,
                use_cache=True,
                output_hidden_states=False,
            )
            past_key_values = lat_out.past_key_values
            latent_embd = lat_out.last_hidden_state[:, -1:, :]
            if self.use_prj:
                latent_embd = self.prj(latent_embd)

        zero = ref_outputs.logits.new_zeros((), dtype=torch.float32)
        probe_loss = zero
        ce_loss = zero
        distill_loss = zero

        # 4. CSD probe pass & loss
        if self.num_latent > 0 and self.use_probe and eost_positions is not None:
            probe_hidden = self.probe_pass(past_key_values, encoder_attention_mask, enc_len)
            probe_loss = self.probe_loss(probe_hidden, ref_outputs.hidden_states, eost_positions, eost_mask)
            probe_loss = probe_loss * self.probe_loss_factor

        # 5. Student decoder pass + vectorized CODI distillation & CE losses
        if self.num_latent > 0:
            dec_embds = self.embd(decoder_input_ids)
            dec_mask = None
            if self.fix_attn_mask or self.mask_latent_pads:
                dec_ones = torch.ones(
                    (B, self.num_latent + dec_embds.size(1)),
                    dtype=encoder_attention_mask.dtype,
                    device=dev,
                )
                dec_mask = torch.cat([encoder_attention_mask, dec_ones], dim=1)

            dec_out = self.codi(
                inputs_embeds=dec_embds,
                past_key_values=past_key_values,
                attention_mask=dec_mask,
                use_cache=True,
                output_hidden_states=True,
            )

            L = len(dec_out.hidden_states)
            ref_idx = ref_answer_position.view(1, -1, 1, 1).expand(L, -1, 1, self.dim)
            stu_idx = model_answer_position.view(1, -1, 1, 1).expand(L, -1, 1, self.dim)
            ref_sel = torch.stack(ref_outputs.hidden_states, dim=0).detach().gather(2, ref_idx).float()
            stu_sel = torch.stack(dec_out.hidden_states, dim=0).gather(2, stu_idx).float()

            if self.distill_loss_type == "smooth_l1":
                per_layer = F.smooth_l1_loss(stu_sel, ref_sel, reduction="none").mean(dim=(1, 2, 3))
            else:
                per_layer = F.mse_loss(stu_sel, ref_sel, reduction="none").mean(dim=(1, 2, 3))

            if self.distill_loss_div_std:
                std = ref_sel.std(dim=(1, 2, 3)).clamp_min(1e-6)
                per_layer = per_layer / (std * std if self.distill_loss_type == "l2" else std)

            distill_loss = per_layer.mean() * self.distill_loss_factor

            logits = dec_out.logits
            ce_loss = self.loss_fct(
                logits[:, :-1, :].reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
            )

        # 6. Teacher CE loss
        ref_logits = ref_outputs.logits
        ref_ce_loss = self.loss_fct(
            ref_logits[:, :-1, :].reshape(-1, ref_logits.size(-1)),
            ref_labels[:, 1:].reshape(-1),
        ) * self.ref_loss_factor

        loss = ce_loss + distill_loss + ref_ce_loss + probe_loss

        # Return tensors only (required for multi-GPU DataParallel.gather)
        return {
            "loss": loss,
            "ce_loss": ce_loss.detach(),
            "distill_loss": distill_loss.detach(),
            "ref_ce_loss": ref_ce_loss.detach(),
            "probe_loss": probe_loss.detach(),
        }