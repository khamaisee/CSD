import hashlib
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Dict, Sequence

import torch
from torch.utils.data import Dataset
import transformers
from transformers import Trainer, TrainerCallback
from peft import LoraConfig, TaskType
from datasets import load_dataset

from src.model import (
    CSD,
    ModelArguments,
    DataArguments,
    TrainingArguments,
)

IGNORE_INDEX = -100


class CustomTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._metric_sums = None
        self._metric_steps = 0

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs)
        # .mean() handles both single-GPU scalars and multi-GPU DataParallel vectors
        loss = outputs["loss"].mean()

        if model.training:
            with torch.no_grad():
                vals = {
                    k: outputs[k].detach().float().mean()
                    for k in ("ce_loss", "distill_loss", "ref_ce_loss", "probe_loss")
                }
                if self._metric_sums is None:
                    self._metric_sums = vals
                else:
                    for k, v in vals.items():
                        self._metric_sums[k] = self._metric_sums[k] + v
                self._metric_steps += 1

        return (loss, outputs) if return_outputs else loss

    def log(self, logs: Dict[str, float], start_time=None) -> None:
        if "loss" in logs and self._metric_sums is not None and self._metric_steps > 0:
            for k, v in self._metric_sums.items():
                logs[k] = round((v / self._metric_steps).item(), 4)
            self._metric_sums = None
            self._metric_steps = 0
        super().log(logs, start_time)


class TimeLimitCallback(TrainerCallback):
    def __init__(self, max_hours: float):
        self.deadline = time.time() + max_hours * 3600

    def on_step_end(self, args, state, control, **kwargs):
        if time.time() > self.deadline:
            control.should_save = True
            control.should_training_stop = True
        return control


def _find_subsequence(seq, sub):
    n, m = len(seq), len(sub)
    for i in range(n - m + 1):
        if seq[i : i + m] == sub:
            return i
    raise ValueError(f"Subsequence {sub} not found in token sequence of length {n}")


def preprocess_fast(
    sources: Sequence[str],
    targets: Sequence[Sequence[str]],
    answers: Sequence[str],
    tokenizer: transformers.PreTrainedTokenizerBase,
    bot_id: int,
    eot_id: int,
    eost_id: int,
    remove_eos: bool,
    max_token_num: int,
) -> Dict:
    print("Batch-tokenizing inputs...")
    sources_id = tokenizer(sources, truncation=True, max_length=256, add_special_tokens=True)["input_ids"]
    answers_id = tokenizer(answers, truncation=True, max_length=256, add_special_tokens=True)["input_ids"]

    # Flatten all CoT steps into one batched Rust tokenizer call
    step_counts = [len(cot) for cot in targets]
    flat_steps = [step for cot in targets for step in cot]
    flat_step_ids = tokenizer(flat_steps, add_special_tokens=False)["input_ids"] if flat_steps else []

    cot_id = []
    offset = 0
    for count in step_counts:
        ids = []
        for s_ids in flat_step_ids[offset : offset + count]:
            ids.extend(s_ids)
            ids.append(eost_id)
        cot_id.append(ids)
        offset += count

    eos_id = tokenizer.eos_token_id
    strip_bos = (
        tokenizer.bos_token_id is not None
        and len(answers_id) > 0
        and len(answers_id[0]) > 0
        and answers_id[0][0] == tokenizer.bos_token_id
    )

    ans_prefix = tokenizer.encode("The answer is:", add_special_tokens=False)
    ans_prefix_len = len(ans_prefix)

    enc_out, dec_out, ref_out, ref_labels_out = [], [], [], []
    ref_ans_pos, model_ans_pos, eost_pos_out = [], [], []

    for s, c, a in zip(sources_id, cot_id, answers_id):
        if strip_bos and a and a[0] == tokenizer.bos_token_id:
            a = a[1:]

        if len(s) + len(c) + len(a) > max_token_num:
            continue

        s_ref = s if remove_eos else s + [eos_id]
        c_ref = c if remove_eos else c + [eos_id]
        a_ref = a + [eos_id]

        ref = s_ref + c_ref + a_ref
        ref_lbl = [IGNORE_INDEX] * len(s_ref) + c_ref + a_ref

        enc = s_ref + [bot_id]
        dec_prefix = [eot_id] if remove_eos else [eot_id, eos_id]
        dec = dec_prefix + a_ref

        # O(1) exact answer position (falls back to scan only if BPE merged across boundary)
        if a[:ans_prefix_len] == ans_prefix:
            offset_in_a = ans_prefix_len
        else:
            offset_in_a = _find_subsequence(a, ans_prefix) + ans_prefix_len

        ref_pos = len(s_ref) + len(c_ref) + offset_in_a
        mod_pos = len(dec_prefix) + offset_in_a
        eost_pos = [idx for idx, tok in enumerate(ref) if tok == eost_id]

        enc_out.append(torch.tensor(enc, dtype=torch.long))
        dec_out.append(torch.tensor(dec, dtype=torch.long))
        ref_out.append(torch.tensor(ref, dtype=torch.long))
        ref_labels_out.append(torch.tensor(ref_lbl, dtype=torch.long))
        ref_ans_pos.append(ref_pos)
        model_ans_pos.append(mod_pos)
        eost_pos_out.append(torch.tensor(eost_pos, dtype=torch.long))

    print(f"Kept {len(enc_out)} tokenized examples.")
    return dict(
        encoder_input_ids=enc_out,
        decoder_input_ids=dec_out,
        ref_input_ids=ref_out,
        labels=dec_out,
        ref_answer_position=ref_ans_pos,
        model_answer_position=model_ans_pos,
        ref_labels=ref_labels_out,
        eost_positions=eost_pos_out,
    )


class SupervisedDataset(Dataset):
    def __init__(self, data_name, raw_data, tokenizer, bot, eot, eost, model_args, training_args):
        super().__init__()
        self.data_name = data_name

        cache_root = training_args.cache_dir or "/tmp/csd_cache"
        cache_sig = (
            f"v1|{model_args.model_name_or_path}|{data_name}|{training_args.exp_mode}|"
            f"{training_args.exp_data_num}|{training_args.include_last_cot}|"
            f"{training_args.remove_eos}|{training_args.max_token_num}|{bot}|{eot}|{eost}"
        )
        cache_key = hashlib.md5(cache_sig.encode()).hexdigest()[:12]
        cache_path = os.path.join(cache_root, f"csd_dataset_{cache_key}.pt")

        if os.path.exists(cache_path):
            print(f"Loading cached tokenized dataset from {cache_path}...")
            self.data_dict = torch.load(cache_path, weights_only=False)
            self.keys = list(self.data_dict.keys())
            print(f"Loaded {len(self)} cached examples.")
            return

        logging.warning("Formatting inputs...")
        questions, cots, answers = [], [], []
        sep = ". " if "full" in self.data_name else " "

        for example in raw_data:
            if training_args.exp_mode and len(questions) >= training_args.exp_data_num:
                break

            if "icot" not in self.data_name:
                raise NotImplementedError(f"Dataset {self.data_name} is not supported.")

            if example.get("question") is None or example.get("cot") is None or example.get("answer") is None:
                continue

            ans_tokens = str(example["answer"]).strip().split()
            if not ans_tokens:
                continue
            answer = ans_tokens[-1].replace("####", "")
            if not answer or not answer[0].isdigit():
                continue

            cot = [s for s in str(example["cot"]).split(sep) if s.strip()]
            if not training_args.include_last_cot:
                cot = cot[:-1]

            questions.append(str(example["question"]))
            cots.append(cot)
            answers.append(f"The answer is: {answer}")

        print(f"{len(cots)} formatted examples...")
        self.data_dict = preprocess_fast(
            sources=questions,
            targets=cots,
            answers=answers,
            tokenizer=tokenizer,
            bot_id=bot,
            eot_id=eot,
            eost_id=eost,
            remove_eos=training_args.remove_eos,
            max_token_num=training_args.max_token_num,
        )
        self.keys = list(self.data_dict.keys())

        try:
            os.makedirs(cache_root, exist_ok=True)
            torch.save(self.data_dict, cache_path)
            print(f"Saved dataset cache to {cache_path}")
        except OSError as e:
            logging.warning(f"Could not save dataset cache to {cache_path}: {e}")

    def __len__(self):
        return len(self.data_dict["encoder_input_ids"])

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        return {key: self.data_dict[key][i] for key in self.keys}


@dataclass
class DataCollatorForSupervisedDataset:
    tokenizer: transformers.PreTrainedTokenizerBase
    num_latent: int

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        pad_id = self.tokenizer.pad_token_id
        encoder_input_ids = [inst["encoder_input_ids"] for inst in instances]
        decoder_input_ids = [inst["decoder_input_ids"] for inst in instances]
        ref_input_ids = [inst["ref_input_ids"] for inst in instances]
        labels = [inst["labels"] for inst in instances]
        ref_labels = [inst["ref_labels"] for inst in instances]
        ref_answer_position = [inst["ref_answer_position"] for inst in instances]
        model_answer_position = [inst["model_answer_position"] for inst in instances]

        # Left-pad encoder_input_ids
        reversed_enc = [seq.flip(0) for seq in encoder_input_ids]
        encoder_input_ids = torch.nn.utils.rnn.pad_sequence(
            reversed_enc, batch_first=True, padding_value=pad_id
        ).flip(1)

        # Right-pad teacher and decoder sequences
        ref_input_ids = torch.nn.utils.rnn.pad_sequence(ref_input_ids, batch_first=True, padding_value=pad_id)
        ref_labels = torch.nn.utils.rnn.pad_sequence(ref_labels, batch_first=True, padding_value=IGNORE_INDEX)
        decoder_input_ids = torch.nn.utils.rnn.pad_sequence(decoder_input_ids, batch_first=True, padding_value=pad_id)
        labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX)

        # <eost> positions capped at K = num_latent
        eost_positions = [inst["eost_positions"][: self.num_latent] for inst in instances]
        eost_mask = [torch.ones(len(p), dtype=torch.long) for p in eost_positions]
        eost_positions = torch.nn.utils.rnn.pad_sequence(eost_positions, batch_first=True, padding_value=0)
        eost_mask = torch.nn.utils.rnn.pad_sequence(eost_mask, batch_first=True, padding_value=0)

        return dict(
            encoder_input_ids=encoder_input_ids,
            decoder_input_ids=decoder_input_ids,
            ref_input_ids=ref_input_ids,
            labels=labels,
            encoder_attention_mask=encoder_input_ids.ne(pad_id),
            ref_answer_position=torch.tensor(ref_answer_position, dtype=torch.long),
            model_answer_position=torch.tensor(model_answer_position, dtype=torch.long),
            ref_attention_mask=ref_input_ids.ne(pad_id),
            ref_labels=ref_labels,
            eost_positions=eost_positions,
            eost_mask=eost_mask,
        )


def build_lora_config(model_args: ModelArguments) -> LoraConfig:
    name_lower = model_args.model_name_or_path.lower()
    if any(n in name_lower for n in ["llama", "mistral", "falcon", "qwen"]):
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]
    elif "phi" in name_lower:
        target_modules = ["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"]
    elif "gpt2" in name_lower:
        target_modules = ["c_attn", "c_proj", "c_fc"]
    else:
        raise ValueError(f"Unsupported model for LoRA target_modules: {model_args.model_name_or_path}")

    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=model_args.lora_r,
        lora_alpha=model_args.lora_alpha,
        lora_dropout=model_args.lora_dropout,
        target_modules=target_modules,
        fan_in_fan_out=("gpt2" in name_lower),
        init_lora_weights=True,
    )


def make_supervised_data_module(tokenizer, model, model_args, data_args, training_args) -> Dict:
    logging.warning("Downloading Data")
    if "icot" in data_args.data_name:
        dataset_id = "zen-E/GSM8k-Aug-NL" if "full" in data_args.data_name else "zen-E/GSM8k-Aug"
        dataset = load_dataset(dataset_id)["train"]
        train_dataset = SupervisedDataset(
            data_name=data_args.data_name,
            raw_data=dataset,
            tokenizer=tokenizer,
            bot=model.bot_id,
            eot=model.eot_id,
            eost=model.eost_id,
            model_args=model_args,
            training_args=training_args,
        )
        data_collator = DataCollatorForSupervisedDataset(
            tokenizer=tokenizer,
            num_latent=training_args.num_latent,
        )
        return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)
    raise NotImplementedError(f"Dataset {data_args.data_name} is not supported.")


def train():
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    lora_config = build_lora_config(model_args) if (training_args.use_lora and model_args.lora_init) else None
    model = CSD(model_args, training_args, lora_config)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        token=model_args.token,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        tokenizer.pad_token_id = model.pad_token_id

    training_args.output_dir = os.path.join(
        training_args.output_dir,
        training_args.expt_name,
        model_args.model_name_or_path.split("/")[-1],
        f"ep_{int(training_args.num_train_epochs)}",
        f"lr_{training_args.learning_rate}",
        f"seed_{training_args.seed}",
    )

    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    data_module = make_supervised_data_module(tokenizer, model, model_args, data_args, training_args)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    callbacks = [TimeLimitCallback(training_args.max_hours)] if training_args.max_hours > 0 else []
    trainer = CustomTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        callbacks=callbacks,
        **data_module,
    )
    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)

    trainer.save_state()
    trainer.save_model(output_dir=training_args.output_dir)


if __name__ == "__main__":
    train()