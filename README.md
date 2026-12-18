# CSD: compressing per step of continuous chain-of-thought via self-distillation

CSD is a fork of [CODI](https://github.com/zhenyi4/codi) ("CODI: Compressing Chain-of-Thought into Continuous Space via Self-Distillation", Shen et al., EMNLP 2025).

CODI trains a model to reason in continuous latent thoughts instead of words. It aligns the student (latent reasoning) with the teacher (written reasoning) at **one** point: the hidden state just before the answer, across all layers.

CSD adds a **per-step** signal: after the latent thoughts, the student gets K read-only *probe* tokens, and probe k is aligned with the teacher's hidden state at the end of reasoning step k, across all layers. The goal is to give every latent thought its own target, instead of only the final one.

This is a learning project, currently at the small-prototype stage (GPT-2, Colab T4).

## How it works

### What CODI already does

One shared model (GPT-2 + LoRA) plays two roles in each training step:

- **Teacher:** reads the question, the written reasoning steps and the answer.
- **Student:** reads the question, thinks in `num_latent` continuous thoughts (each thought is the last hidden state, fed back in as the next input), then writes the answer.

The loss is the sum of:
- the student's answer loss (cross-entropy),
- the teacher's loss on its reasoning and answer (cross-entropy),
- a distillation loss between student and teacher hidden states at the `:` of `"The answer is:"`, averaged over all layers.

### What CSD adds

![CSD overview](assets/csd_overview.png)

**Teacher side.** The token `<eost>` ("end of step") is inserted after every reasoning step:

```
question <|endoftext|> <<12/60=0.2>> <eost> <<0.2*50=10>> <eost> <|endoftext|> The answer is: 10 <|endoftext|>
```

The teacher's hidden states at each `<eost>` summarize the reasoning up to that step.

**Student side.** After the latent thoughts, K = `num_latent` probe tokens are run on top of the cache (`CSD.probe_pass`). Each probe:

- uses the `<eost>` embedding as its input (the same input the teacher sees),
- attends to the real question tokens, latents 0..k, and itself,
- is never attended to by anything else: its keys and values are thrown away, so the latents and the answer never see it.

**Probe loss** (`CSD.probe_loss`). For every real step k and every hidden-state layer (13 for GPT-2):

- distance (SmoothL1, or MSE with `--distill_loss_type l2`) between probe k and the teacher's k-th `<eost>`,
- averaged over the real steps (padding slots are masked out),
- combined over layers with fixed weights (`--probe_layer_weights`),
- optionally passed through one linear layer per layer first (`--probe_prj`, identity-initialized).

Teacher targets are detached, so gradients flow only into the student side.

**Total loss** = CODI's three losses + `probe_loss_factor` × probe loss.

### Special tokens (GPT-2)

| Token | Id | Used in |
|---|---|---|
| `[PAD]` | 50257 | padding |
| `<bot>` | 50258 | student: start of thinking |
| `<eot>` | 50259 | student: end of thinking |
| `<eost>` | 50260 | teacher: end of each step; student: probe input |

## Data

`--data_name icot` uses [zen-E/GSM8k-Aug](https://huggingface.co/datasets/zen-E/GSM8k-Aug) (~385k GSM8K problems with equation steps like `<<12/60=0.2>>`). `icot-full` uses the natural-language version.

- Steps are split on spaces (`icot`) or on `". "` (`icot-full`).
- The last step is dropped unless `--include_last_cot True` (it usually contains the answer).
- Examples with negative answers or more than `max_token_num` tokens are skipped.
- At most K = `num_latent` steps are aligned per example: extra steps are cut, missing ones are padded and masked (`eost_mask`).

## Repository layout

```
src/model.py       CSD model: CODI + probe pass + probe loss, all arguments
train.py           data pipeline (steps, <eost> positions, collator) and training
test.py            GSM8K evaluation (latent thoughts, then greedy answer decoding)
requirements.txt   pinned library versions
```

## Setup

Tested on Google Colab with a **T4 GPU** (not TPU), Python 3.13.

```bash
pip install -r requirements.txt
```

Then restart the runtime (in Colab: Runtime → Restart session).

**Keep the pinned versions.** `probe_pass` relies on `transformers==4.52.4` returning the KV cache as a tuple that each call copies. In newer versions the cache is one shared object, and the probe tokens would end up in the answer's context. Newer versions also reject the `resume_download` argument used when loading the model.

### Running on Colab from this repo

Store a GitHub personal access token as a Colab secret named `GH_TOKEN`, then:

```python
from google.colab import userdata
token = userdata.get('GH_TOKEN')
!git clone https://{token}@github.com/YOUR_USERNAME/csd.git
%cd csd
!pip install -q -r requirements.txt
```

In Colab, prefix the shell commands below with `!`.

## Training

Smoke test first (200 examples, 5 steps, about 2 minutes):

```bash
python train.py \
  --model_name_or_path gpt2 --data_name icot \
  --lora_init True --use_lora True --num_latent 6 \
  --exp_mode True --exp_data_num 200 --max_steps 5 \
  --output_dir outputs --expt_name smoke \
  --per_device_train_batch_size 16 --learning_rate 3e-4 --logging_steps 1 \
  --save_safetensors False --save_strategy no --report_to none \
  --use_probe True --mask_latent_pads False
```

Prototype run (20k examples, 3 epochs, about 1 hour on a T4):

```bash
python train.py \
  --model_name_or_path gpt2 --data_name icot \
  --lora_init True --use_lora True --num_latent 6 \
  --exp_mode True --exp_data_num 20000 --num_train_epochs 3 \
  --output_dir outputs --expt_name csd_proto \
  --per_device_train_batch_size 16 --learning_rate 3e-4 --logging_steps 20 \
  --save_safetensors False --save_strategy epoch --save_total_limit 1 --report_to none \
  --use_probe True --mask_latent_pads False
```

For the plain CODI baseline, run the same command with `--use_probe False`.

Notes:
- Don't use `--bf16` on a T4; the model loads in fp16 by default.
- `--save_safetensors False` is required: GPT-2 shares its input and output embedding matrix, which safetensors refuses to save.

## Evaluation

Every model-related flag must match the training run (`num_latent`, `mask_latent_pads`, `use_prj`, `remove_eos`, `lora_alpha`, ...), otherwise the test runs the model differently from how it was trained.

```bash
python test.py \
  --data_name gsm8k --model_name_or_path gpt2 \
  --lora_init True --use_lora True --num_latent 6 \
  --inf_latent_iterations 6 --inf_num_iterations 1 --greedy True --batch_size 64 \
  --mask_latent_pads False \
  --ckpt_dir outputs/csd_proto/gpt2/ep_3/lr_0.0003/seed_42 \
  --output_dir outputs
```

Find the exact checkpoint folder with `find outputs -name "pytorch_model.bin"`. Probes are training-only: evaluation runs exactly like CODI.

## New arguments

| Argument | Default | Meaning |
|---|---|---|
| `--use_probe` | `True` | add the per-step probe loss |
| `--probe_loss_factor` | `1.0` | weight of the probe loss |
| `--probe_layer_weights` | `uniform` | `uniform`, `linear` (higher layers count more), or a comma-separated list with one weight per hidden-state layer (13 for GPT-2) |
| `--probe_prj` | `False` | one linear layer per hidden-state layer on the student probes, identity-initialized |
| `--mask_latent_pads` | `True` | latents don't attend to the question's left padding (CODI: they do) |

## Results so far

| Run | Data | Epochs | GSM8K accuracy |
|---|---|---|---|
| CODI baseline (GPT-2, lr 3e-4, batch 16) | 20k examples | 3 | 2.12% |
| CSD (same settings) | 20k examples | 3 | pending |

The prototype is far below the paper's setup (40 epochs on all ~385k examples, lr 3e-3, batch 128, projection on), so these numbers are only for comparing CODI and CSD under the same small budget.

## Known issues and next steps

- With `mask_latent_pads True`, the answer tokens (in training and in `test.py`) still attend to the question's padding.
- Optimizations planned before longer runs:
  - run the teacher once per step instead of twice (the targets are already detached),
  - `--print_loss False` and log `probe_loss` through the Trainer,
  - fast tokenizer, and cache the processed dataset to disk,
  - larger batch size,
  - resume from checkpoints, with checkpoints saved to Google Drive.
- Full-data runs of CODI and CSD with identical settings.

## Credits

Built on the official [CODI implementation](https://github.com/zhenyi4/codi) by Zhenyi Shen et al. The GSM8k-Aug dataset comes from the implicit chain-of-thought work of Deng et al. (2023). `test.py` keeps the Apache 2.0 header from Stanford Alpaca.
