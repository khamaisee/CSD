#    Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import logging
import math
import os
import re

import torch
import transformers
from torch.nn import functional as F
from peft import LoraConfig, TaskType
from datasets import load_dataset, concatenate_datasets
from safetensors.torch import load_file

from src.model import (
    CSD,
    ModelArguments,
    DataArguments,
    TrainingArguments,
)

do_print = False
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_lora_config(model_args: ModelArguments) -> LoraConfig:
    name_lower = model_args.model_name_or_path.lower()
    if any(n in name_lower for n in ["llama", "mistral", "falcon", "qwen"]):
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]
    elif "phi" in name_lower:
        target_modules = ["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"]
    elif "gpt2" in name_lower:
        target_modules = ["c_attn", "c_proj", "c_fc"]
    else:
        raise ValueError(f"Unsupported model: {model_args.model_name_or_path}")

    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=True,
        r=model_args.lora_r,
        lora_alpha=model_args.lora_alpha,
        lora_dropout=model_args.lora_dropout,
        target_modules=target_modules,
        fan_in_fan_out=("gpt2" in name_lower),
        init_lora_weights=True,
    )


def load_eval_model_and_data(model_args, data_args, training_args):
    model_args.train = False
    lora_config = build_lora_config(model_args) if (training_args.use_lora and model_args.lora_init) else None
    model = CSD(model_args, training_args, lora_config)

    safetensors_path = os.path.join(model_args.ckpt_dir, "model.safetensors")
    bin_path = os.path.join(model_args.ckpt_dir, "pytorch_model.bin")
    if os.path.exists(safetensors_path):
        state_dict = load_file(safetensors_path)
    else:
        state_dict = torch.load(bin_path, map_location="cpu", weights_only=True)

    model.load_state_dict(state_dict, strict=False)
    model.codi.tie_weights()

    eval_dtype = torch.bfloat16 if training_args.bf16 else torch.float16
    model = model.to(device=device, dtype=eval_dtype)
    model.eval()

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        token=model_args.token,
        model_max_length=training_args.model_max_length,
        padding_side="left",
        use_fast=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        tokenizer.pad_token_id = model.pad_token_id

    logging.warning("Downloading Data")
    question_name = "question"
    answer_name = "answer"
    if data_args.data_name == "gsm-hard":
        test_set = load_dataset("juyoung-trl/gsm-hard")["train"]
        question_name, answer_name = "instruction", "response"
    elif data_args.data_name == "multi-arith":
        test_set = load_dataset("ChilleD/MultiArith")["test"]
        answer_name = "final_ans"
    elif data_args.data_name == "svamp":
        ds = load_dataset("ChilleD/SVAMP")
        test_set = concatenate_datasets([ds["train"], ds["test"]])
        question_name, answer_name = "question_concat", "Answer"
    elif data_args.data_name == "commonsense":
        test_set = load_dataset("zen-E/CommonsenseQA-GPT4omini")["validation"]
    elif data_args.data_name == "gsm8k":
        test_set = load_dataset("gsm8k", "main")["test"]
    else:
        raise NotImplementedError(f"Unsupported dataset: {data_args.data_name}")

    questions = [example[question_name].strip().replace("  ", " ") for example in test_set]
    answers = []
    for example in test_set:
        val = example[answer_name]
        if isinstance(val, bool):
            answers.append(val)
        elif val in ("True", "False"):
            answers.append(val == "True")
        elif isinstance(val, str) and val in "ABCDE" and len(val) == 1:
            answers.append(val)
        else:
            ans = val.split("####")[-1] if "####" in str(val) else str(val)
            ans = ans.replace(",", "")
            try:
                answers.append(float(ans))
            except ValueError:
                answers.append(float("inf"))

    # Sort by length to minimize left-padding waste, keeping original index map
    order = sorted(range(len(questions)), key=lambda idx: len(questions[idx]))
    sorted_questions = [questions[i] for i in order]

    eval_steps = math.ceil(len(sorted_questions) / data_args.batch_size)
    logging.warning(
        f"Total examples: {len(questions)} | eval batch size: {data_args.batch_size} | eval steps: {eval_steps}"
    )

    batches = []
    bot_ids = [model.bot_id] if training_args.remove_eos else [tokenizer.eos_token_id, model.bot_id]
    bot_base = torch.tensor(bot_ids, dtype=torch.long)

    for i in range(eval_steps):
        chunk = sorted_questions[i * data_args.batch_size : (i + 1) * data_args.batch_size]
        batch = tokenizer(chunk, return_tensors="pt", padding="longest")
        bs = batch["input_ids"].size(0)
        bot_tensor = bot_base.unsqueeze(0).expand(bs, -1)
        batch["input_ids"] = torch.cat((batch["input_ids"], bot_tensor), dim=1)
        batch["attention_mask"] = torch.cat((batch["attention_mask"], torch.ones_like(bot_tensor)), dim=1)
        batches.append(batch)

    return model, tokenizer, questions, answers, order, batches


@torch.inference_mode()
def run_eval_pass(model, tokenizer, questions, answers, order, batches, data_args, training_args):
    gen_kwargs = {
        "max_new_tokens": 256,
        "temperature": 0.1,
        "top_k": 40,
        "top_p": 0.95,
    }

    eot_ids = [model.eot_id] if training_args.remove_eos else [model.eot_id, tokenizer.eos_token_id]
    eot_base_emb = model.embd(torch.tensor(eot_ids, dtype=torch.long, device=device)).unsqueeze(0)

    sorted_preds = []
    sorted_decoded = []
    len_cot = []
    inf_latent_iterations = training_args.inf_latent_iterations
    mask_pads = training_args.mask_latent_pads or training_args.fix_attn_mask

    for batch_cpu in batches:
        input_ids = batch_cpu["input_ids"].to(device, non_blocking=True)
        attn_mask = batch_cpu["attention_mask"].to(device, non_blocking=True)
        bs, enc_len = input_ids.shape

        # 1. Encode question (backbone only)
        enc_out = model.backbone(
            input_ids=input_ids,
            attention_mask=attn_mask,
            use_cache=True,
            output_hidden_states=False,
        )
        past_key_values = enc_out.past_key_values
        latent_embd = enc_out.last_hidden_state[:, -1:, :]
        if training_args.use_prj:
            latent_embd = model.prj(latent_embd)

        # 2. Latent reasoning loop (backbone only)
        full_latent_mask = None
        if training_args.mask_latent_pads and inf_latent_iterations > 0:
            full_latent_mask = torch.cat(
                [attn_mask, torch.ones((bs, inf_latent_iterations), dtype=attn_mask.dtype, device=device)],
                dim=1,
            )

        for i in range(inf_latent_iterations):
            latent_mask = full_latent_mask[:, : enc_len + i + 1] if full_latent_mask is not None else None
            lat_out = model.backbone(
                inputs_embeds=latent_embd,
                past_key_values=past_key_values,
                attention_mask=latent_mask,
                use_cache=True,
                output_hidden_states=False,
            )
            past_key_values = lat_out.past_key_values
            latent_embd = lat_out.last_hidden_state[:, -1:, :]
            if training_args.use_prj:
                latent_embd = model.prj(latent_embd)

        # 3. Autoregressive answer decoding (vectorized, 1 GPU->CPU transfer per batch)
        cur_emb = eot_base_emb.expand(bs, -1, -1)
        finished = torch.zeros(bs, dtype=torch.bool, device=device)
        generated = []

        # Pre-allocate decoder attention mask if masking question left-pads
        dec_full_mask = None
        if mask_pads:
            max_total = enc_len + inf_latent_iterations + cur_emb.size(1) + gen_kwargs["max_new_tokens"]
            dec_full_mask = torch.ones((bs, max_total), dtype=attn_mask.dtype, device=device)
            dec_full_mask[:, :enc_len] = attn_mask
            cur_len = enc_len + inf_latent_iterations

        for _ in range(gen_kwargs["max_new_tokens"]):
            step_mask = None
            if dec_full_mask is not None:
                cur_len += cur_emb.size(1)
                step_mask = dec_full_mask[:, :cur_len]

            out = model.codi(
                inputs_embeds=cur_emb,
                attention_mask=step_mask,
                past_key_values=past_key_values,
                use_cache=True,
                output_hidden_states=False,
                output_attentions=False,
            )
            past_key_values = out.past_key_values
            logits = out.logits[:, -1, : model.pad_token_id].float()

            if training_args.greedy:
                next_token_ids = logits.argmax(dim=-1)
            else:
                logits = logits / gen_kwargs["temperature"]
                if gen_kwargs["top_k"] > 1:
                    min_top_k = torch.topk(logits, gen_kwargs["top_k"], dim=-1).values[:, -1:]
                    logits.masked_fill_(logits < min_top_k, -float("inf"))
                if gen_kwargs["top_p"] < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                    cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    to_remove = cum_probs > gen_kwargs["top_p"]
                    to_remove = to_remove.roll(1, dims=-1)
                    to_remove[:, 0] = False
                    remove_mask = torch.zeros_like(to_remove).scatter_(1, sorted_indices, to_remove)
                    logits.masked_fill_(remove_mask, -float("inf"))
                probs = F.softmax(logits, dim=-1)
                next_token_ids = torch.multinomial(probs, num_samples=1).squeeze(-1)

            next_token_ids = torch.where(finished, model.pad_token_id, next_token_ids)
            generated.append(next_token_ids)
            finished |= next_token_ids == tokenizer.eos_token_id

            if finished.all():
                break

            cur_emb = model.embd(next_token_ids).unsqueeze(1)

        batch_tokens = torch.stack(generated, dim=1).cpu().tolist()
        for seq in batch_tokens:
            # Trim at first pad or eos
            trimmed = []
            for tok in seq:
                if tok == model.pad_token_id:
                    break
                trimmed.append(tok)
                if tok == tokenizer.eos_token_id:
                    break
            len_cot.append(len(trimmed))
            decoded = tokenizer.decode(trimmed, skip_special_tokens=True)
            sorted_decoded.append(decoded)
            sorted_preds.append(extract_answer_number(decoded, data_args.data_name))

    # Restore original dataset order
    preds = [None] * len(questions)
    decoded_all = [None] * len(questions)
    for sorted_idx, orig_idx in enumerate(order):
        preds[orig_idx] = sorted_preds[sorted_idx]
        decoded_all[orig_idx] = sorted_decoded[sorted_idx]

    if do_print:
        for idx in range(len(questions)):
            print(f"Question {idx} Starts...")
            print(f"Q: {questions[idx]}")
            print(decoded_all[idx])
            print(f"Prediction={preds[idx]}; Groundtruth={answers[idx]}\n")

    accuracy = compute_accuracy(answers, preds)
    print(f"adapter: {model_args.adapter_name_or_path} | {data_args.data_name} test accuracy: {100 * accuracy:.2f}%")
    print(f"average length of COT: {sum(len_cot) / len(len_cot):.2f}")
    return 100.0 * accuracy


def extract_answer_number(sentence: str, data_name: str):
    sentence = sentence.replace(",", "")
    pred = re.findall(r"-?\d+\.?\d*", sentence)
    if not pred:
        if "commonsense" in data_name:
            ans = sentence.split("The answer is:")[-1].strip()
            return ans[0] if ans and ans[0] in "ABCDE" else "C"
        if "strategy" in data_name or "prontoqa" in data_name.lower():
            if "True" in sentence:
                return True
            if "False" in sentence:
                return False
            raise ValueError(f"Could not parse boolean answer from: {sentence}")
        return float("inf")
    return float(pred[-1])


def compute_accuracy(gold: list, pred: list) -> float:
    acc = 0.0
    for p, g in zip(pred, gold):
        if isinstance(p, list):
            if g in p:
                acc += 1
        elif p == g:
            acc += 1
    return acc / len(gold)


if __name__ == "__main__":
    print(device)
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    model, tokenizer, questions, answers, order, batches = load_eval_model_and_data(
        model_args, data_args, training_args
    )

    accu_list = []
    for _ in range(training_args.inf_num_iterations):
        accu = run_eval_pass(model, tokenizer, questions, answers, order, batches, data_args, training_args)
        accu_list.append(accu)
    print(f"Average accuracy over {training_args.inf_num_iterations} sampling: {sum(accu_list) / len(accu_list):.2f}%")