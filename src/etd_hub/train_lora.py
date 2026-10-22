"""LoRA fine-tuning of an open-weight instruct model on EDT-HUB QA pairs.

Complements the Azure AI Foundry closed-model fine-tunes (finetune /
finetune_v3): this script trains an open-weight base locally or on Azure ML
managed compute and writes a merged, standalone model (safetensors + tokenizer)
to --output. Requires the `lora` extra: `uv sync --extra lora`.

Run:
    uv run etd-hub train-lora --train data/ft_train.jsonl --valid data/ft_valid.jsonl \
        --base-model Qwen/Qwen2.5-0.5B-Instruct --epochs 1 --output models/edthub-ft
"""

import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments


class ChatSFTDataset(Dataset):
    """Chat-records (system/user/assistant); loss only on the assistant turn."""

    def __init__(self, path: str, tokenizer, max_len: int = 1024):
        self.items = []
        for line in Path(path).read_text().splitlines():
            messages = json.loads(line)["messages"]
            prompt_ids = tokenizer.apply_chat_template(messages[:2], tokenize=True, add_generation_prompt=True)
            full_ids = tokenizer.apply_chat_template(messages, tokenize=True)
            labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
            self.items.append({"input_ids": full_ids[:max_len], "labels": labels[:max_len]})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch, pad_id):
    maxlen = max(len(b["input_ids"]) for b in batch)
    return {
        "input_ids": torch.tensor([b["input_ids"] + [pad_id] * (maxlen - len(b["input_ids"])) for b in batch]),
        "labels": torch.tensor([b["labels"] + [-100] * (maxlen - len(b["labels"])) for b in batch]),
        "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (maxlen - len(b["input_ids"])) for b in batch]),
    }


def main(argv: list[str] = None):
    ap = argparse.ArgumentParser(description="LoRA SFT of an open-weight instruct model on chat-format JSONL records.")
    ap.add_argument("--train", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--learning-rate", type=float, default=2e-4)
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)

    tok = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(Path(args.output).parent / "_trainer_tmp"),
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            per_device_eval_batch_size=4,
            num_train_epochs=args.epochs,
            learning_rate=args.learning_rate,
            logging_steps=10,
            eval_strategy="epoch",
            save_strategy="no",
            fp16=torch.cuda.is_available(),
            gradient_checkpointing=True,
            report_to=[],
        ),
        train_dataset=ChatSFTDataset(args.train, tok, args.max_len),
        eval_dataset=ChatSFTDataset(args.valid, tok, args.max_len),
        data_collator=lambda b: collate(b, pad_id),
    )
    trainer.train()

    merged = model.merge_and_unload()
    merged.save_pretrained(args.output)
    tok.save_pretrained(args.output)
    print(f"saved merged model to {args.output}")


if __name__ == "__main__":
    main()
