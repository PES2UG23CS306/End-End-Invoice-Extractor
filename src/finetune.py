"""
Unit 4: Fine-Tuning Pipeline
Fine-tunes a small LLM (Phi-3 Mini / LLaMA-3.1-8B) on invoice extraction
using LoRA/PEFT for efficient training.

Training strategy:
- Dataset: SROIE + CORD + synthetic masked invoices
- Task: Given OCR text with MASKED fields → predict masked values
- Method: Supervised fine-tuning (SFT) with LoRA adapters

Usage:
  python finetune.py --base_model microsoft/phi-3-mini-4k-instruct \
                     --dataset_path ./data/training \
                     --output_dir ./models/invoice-extractor-lora \
                     --epochs 3
"""

import os
import json
import random
import logging
import argparse
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


# ── Dataset Generation ────────────────────────────────────────────────────────

MASK_TOKEN = "[MASKED]"

FIELDS_TO_MASK = [
    "total_amount", "subtotal", "tax_amount", "invoice_number",
    "invoice_date", "vendor_name", "due_date",
]

SYSTEM_INSTRUCTION = """You are an expert invoice field extractor. 
Given invoice OCR text with some fields masked as [MASKED], reconstruct the masked values.
Return ONLY a JSON object with the masked field names and their reconstructed values."""


def mask_invoice_fields(invoice_dict: dict, mask_ratio: float = 0.3) -> tuple[dict, dict]:
    """
    Randomly mask fields in an invoice.
    Returns (masked_invoice, ground_truth_for_masked_fields)
    """
    fields_to_consider = [f for f in FIELDS_TO_MASK if invoice_dict.get(f) is not None]
    n_to_mask = max(1, int(len(fields_to_consider) * mask_ratio))
    masked_fields = random.sample(fields_to_consider, min(n_to_mask, len(fields_to_consider)))

    masked = dict(invoice_dict)
    ground_truth = {}
    for field in masked_fields:
        ground_truth[field] = masked[field]
        masked[field] = MASK_TOKEN

    return masked, ground_truth


def invoice_to_ocr_text(invoice_dict: dict) -> str:
    """Simulate OCR text from structured invoice fields."""
    lines = []
    field_labels = {
        "vendor_name": "VENDOR",
        "invoice_number": "INVOICE NO",
        "invoice_date": "DATE",
        "due_date": "DUE DATE",
        "subtotal": "SUBTOTAL",
        "tax_rate_percent": "TAX RATE",
        "tax_amount": "TAX AMOUNT",
        "total_amount": "TOTAL DUE",
        "currency": "CURRENCY",
        "payment_terms": "PAYMENT TERMS",
    }
    for field, label in field_labels.items():
        val = invoice_dict.get(field)
        if val is not None:
            lines.append(f"{label}: {val}")
    return "\n".join(lines)


def build_training_sample(masked_invoice: dict, ground_truth: dict) -> dict:
    """Build a single training sample in chat format."""
    ocr_text = invoice_to_ocr_text(masked_invoice)
    masked_fields = list(ground_truth.keys())

    user_message = f"""Extract the following masked fields from this invoice OCR text.
Masked fields: {masked_fields}

OCR Text:
{ocr_text}

Return JSON with reconstructed values for: {masked_fields}"""

    assistant_message = json.dumps(ground_truth, ensure_ascii=False)

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": assistant_message},
        ]
    }


def generate_synthetic_dataset(n_samples: int = 1000, output_path: str = "./data/training/synthetic.jsonl"):
    """Generate synthetic training data from templated invoices."""
    import random

    vendors = ["Infosys Ltd", "TCS India", "Wipro Technologies", "HCL Corp", "Tech Mahindra"]
    currencies = ["INR", "USD", "EUR"]
    payment_terms = ["Net 30", "Net 15", "Due on Receipt", "Net 60"]

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        for i in range(n_samples):
            subtotal = round(random.uniform(100, 50000), 2)
            tax_rate = random.choice([5, 12, 18, 28])  # GST slabs
            tax_amount = round(subtotal * tax_rate / 100, 2)
            total = round(subtotal + tax_amount, 2)

            invoice = {
                "vendor_name": random.choice(vendors),
                "invoice_number": f"INV-{random.randint(1000, 9999)}-{random.randint(1, 12):02d}",
                "invoice_date": f"{random.randint(1, 28):02d}/{random.randint(1, 12):02d}/2024",
                "due_date": f"{random.randint(1, 28):02d}/{random.randint(1, 12):02d}/2024",
                "subtotal": subtotal,
                "tax_rate_percent": tax_rate,
                "tax_amount": tax_amount,
                "total_amount": total,
                "currency": random.choice(currencies),
                "payment_terms": random.choice(payment_terms),
            }

            masked, ground_truth = mask_invoice_fields(invoice, mask_ratio=random.uniform(0.2, 0.5))
            sample = build_training_sample(masked, ground_truth)
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    logger.info(f"Generated {n_samples} synthetic training samples → {output_path}")
    return output_path


# ── Fine-Tuning ───────────────────────────────────────────────────────────────

@dataclass
class FinetuneConfig:
    base_model: str = "microsoft/phi-3-mini-4k-instruct"
    dataset_path: str = "./data/training/synthetic.jsonl"
    output_dir: str = "./models/invoice-extractor-lora"
    epochs: int = 3
    batch_size: int = 4
    learning_rate: float = 2e-4
    max_seq_length: int = 1024
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list = None  # auto-detect

    def __post_init__(self):
        if self.lora_target_modules is None:
            self.lora_target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"]


def finetune(config: FinetuneConfig):
    """Main fine-tuning function using HuggingFace PEFT + SFTTrainer."""
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
        from peft import LoraConfig, get_peft_model, TaskType
        from trl import SFTTrainer
        from datasets import load_dataset
    except ImportError as e:
        logger.error(f"Missing dependency: {e}")
        logger.error("Install: pip install transformers peft trl datasets accelerate bitsandbytes")
        raise

    logger.info(f"Loading base model: {config.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(config.base_model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    # Load in 4-bit for memory efficiency
    try:
        import torch
        from transformers import BitsAndBytesConfig
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )
        model = AutoModelForCausalLM.from_pretrained(
            config.base_model,
            quantization_config=quantization_config,
            device_map="auto",
            trust_remote_code=True,
        )
    except Exception:
        logger.warning("BitsAndBytes not available — loading in fp32 (slower)")
        model = AutoModelForCausalLM.from_pretrained(
            config.base_model, trust_remote_code=True
        )

    # LoRA config
    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules=config.lora_target_modules,
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Load dataset
    dataset = load_dataset("json", data_files=config.dataset_path, split="train")
    logger.info(f"Training samples: {len(dataset)}")

    def format_sample(sample):
        """Format chat messages into a single training string."""
        messages = sample["messages"]
        text = f"<|system|>\n{messages[0]['content']}\n"
        text += f"<|user|>\n{messages[1]['content']}\n"
        text += f"<|assistant|>\n{messages[2]['content']}<|end|>"
        return {"text": text}

    dataset = dataset.map(format_sample)

    # Training args
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        num_train_epochs=config.epochs,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=config.learning_rate,
        fp16=True,
        logging_steps=50,
        save_strategy="epoch",
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        report_to="none",
    )

    # SFT Trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=config.max_seq_length,
        tokenizer=tokenizer,
    )

    logger.info("Starting fine-tuning...")
    trainer.train()
    trainer.save_model(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)
    logger.info(f"Fine-tuned model saved to: {config.output_dir}")


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate_model(model_path: str, test_data_path: str) -> dict:
    """Evaluate the fine-tuned model on a held-out test set."""
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
    from peft import PeftModel
    import json

    tokenizer = AutoTokenizer.from_pretrained("microsoft/phi-3-mini-4k-instruct")
    base = AutoModelForCausalLM.from_pretrained("microsoft/phi-3-mini-4k-instruct")
    model = PeftModel.from_pretrained(base, model_path)
    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=512)

    with open(test_data_path) as f:
        test_samples = [json.loads(line) for line in f]

    exact_matches = 0
    total_fields = 0
    field_accuracy = {}

    for sample in test_samples[:100]:  # Evaluate on first 100
        messages = sample["messages"]
        prompt = f"<|system|>\n{messages[0]['content']}\n<|user|>\n{messages[1]['content']}\n<|assistant|>\n"
        ground_truth = json.loads(messages[2]["content"])

        try:
            output = pipe(prompt)[0]["generated_text"]
            pred_text = output.split("<|assistant|>")[-1].strip()
            pred_text = pred_text.split("<|end|>")[0].strip()
            predicted = json.loads(pred_text)

            for field, true_val in ground_truth.items():
                pred_val = predicted.get(field)
                total_fields += 1
                if field not in field_accuracy:
                    field_accuracy[field] = {"correct": 0, "total": 0}
                field_accuracy[field]["total"] += 1

                # Numeric comparison with tolerance
                try:
                    true_num = float(str(true_val).replace(",", ""))
                    pred_num = float(str(pred_val).replace(",", ""))
                    if abs(true_num - pred_num) / max(abs(true_num), 1) < 0.01:
                        exact_matches += 1
                        field_accuracy[field]["correct"] += 1
                except Exception:
                    if str(pred_val).strip().lower() == str(true_val).strip().lower():
                        exact_matches += 1
                        field_accuracy[field]["correct"] += 1
        except Exception:
            pass

    results = {
        "overall_accuracy": exact_matches / max(total_fields, 1),
        "per_field_accuracy": {
            f: v["correct"] / max(v["total"], 1) for f, v in field_accuracy.items()
        },
    }
    logger.info(f"Evaluation results: {json.dumps(results, indent=2)}")
    return results


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Invoice Extractor Fine-Tuning")
    parser.add_argument("--mode", choices=["generate_data", "train", "evaluate"], default="generate_data")
    parser.add_argument("--base_model", default="microsoft/phi-3-mini-4k-instruct")
    parser.add_argument("--dataset_path", default="./data/training/synthetic.jsonl")
    parser.add_argument("--output_dir", default="./models/invoice-extractor-lora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--n_samples", type=int, default=2000)
    args = parser.parse_args()

    if args.mode == "generate_data":
        generate_synthetic_dataset(n_samples=args.n_samples, output_path=args.dataset_path)

    elif args.mode == "train":
        config = FinetuneConfig(
            base_model=args.base_model,
            dataset_path=args.dataset_path,
            output_dir=args.output_dir,
            epochs=args.epochs,
        )
        finetune(config)

    elif args.mode == "evaluate":
        evaluate_model(args.output_dir, args.dataset_path)
