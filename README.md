# End-to-End Multi-Language Invoice Extractor
### GenAI Mini Project | PES2UG23CS303, PES2UG23CS306, PES2UG23CS308

---

## Project Overview

A 7-stage AI pipeline that extracts structured data from invoices — including **partially folded, damaged, or missing content** — using a combination of computer vision, multimodal LLMs, RAG-based reconstruction, and a fine-tuned local model.

---

## GenAI Units Coverage

| Unit | What we implement |
|------|-------------------|
| **Unit 1 — LLMs** | GPT-4o / Gemini 1.5 Pro for field extraction |
| **Unit 2 — Prompt Eng + RAG** | Structured JSON prompts; vendor vector DB for missing field reconstruction |
| **Unit 3 — Multimodal + Agents** | Vision LLM for damaged invoice understanding; multi-stage agent pipeline |
| **Unit 4 — Fine-tuning** | LoRA fine-tuning of Phi-3 Mini on masked invoice datasets |

---

## Architecture: 7-Stage Pipeline

```
Input Invoice (damaged/partial/normal)
     │
     ▼
[Stage 1] Damage Detection        ← CV: edge detection, fold creases, occlusions
     │
     ▼
[Stage 2] OCR Extraction          ← EasyOCR / Tesseract with language detection
     │
     ▼
[Stage 3] LLM Field Extraction    ← GPT-4o multimodal / Gemini / Fine-tuned Phi-3
     │
     ▼
[Stage 4] RAG Reconstruction      ← FAISS vector search + math inference for missing fields
     │
     ▼
[Stage 5] Math Validation         ← subtotal + tax = total verification & correction
     │
     ▼
[Stage 6] Hallucination Guard     ← confidence threshold filtering
     │
     ▼
[Stage 7] Output Generation       ← JSON + Excel + annotated image + text report
```

---

## Key Feature: Damaged Invoice Recovery

When a field is missing due to fold/damage/occlusion, the system applies 3 strategies:

1. **Math Reconstruction** (highest confidence ~0.92)
   - `total = subtotal + tax - discount`
   - If 2 of 3 are known, the third is computed

2. **RAG Similarity** (~0.65 confidence)
   - Searches vector store of past invoices from same vendor
   - Returns most common/average value for the missing field

3. **LLM Context Reasoning** (~0.50 confidence)
   - Asks LLM to infer missing field from all other known fields
   - Capped at 0.65 confidence (clearly labeled as INFERRED)

All reconstructed fields are labeled: `EXTRACTED | INFERRED | RECONSTRUCTED | LOW_CONFIDENCE`

---

## Field Schema (20 fields extracted)

```
vendor_name, vendor_address, vendor_gstin, vendor_email
invoice_number, invoice_date, due_date
bill_to_name, bill_to_address, bill_to_gstin
line_items (list), subtotal, tax_rate_percent, tax_amount
discount_amount, total_amount, currency
payment_terms, bank_account_number, payment_method
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt

# OCR system dependency (Ubuntu/Debian)
sudo apt install tesseract-ocr
```

### 2. Run Demo (no API key needed)
```bash
cd invoice_extractor
python demo.py
```

### 3. Run with damage simulation
```bash
python demo.py --simulate_damage fold_horizontal
python demo.py --simulate_damage missing_corner
python demo.py --simulate_damage occlusion
```

### 4. Run with your own invoice + API key
```bash
python demo.py --image /path/to/invoice.jpg --api_key sk-xxx --model gpt-4o
```

### 5. Launch Web App
```bash
streamlit run app.py
```

### 6. Fine-tune (Unit 4)
```bash
# Generate training data
python src/finetune.py --mode generate_data --n_samples 2000

# Train LoRA model (requires GPU)
python src/finetune.py --mode train \
    --base_model microsoft/phi-3-mini-4k-instruct \
    --output_dir ./models/invoice-extractor-lora \
    --epochs 3

# Evaluate
python src/finetune.py --mode evaluate \
    --output_dir ./models/invoice-extractor-lora
```

---

## Project Structure

```
invoice_extractor/
├── src/
│   ├── pipeline.py           ← Main 7-stage orchestrator
│   ├── damage_detector.py    ← CV-based damage detection (Unit 3)
│   ├── ocr_engine.py         ← Multi-backend OCR
│   ├── llm_extractor.py      ← LLM extraction (Unit 1, 2, 3)
│   ├── rag_reconstructor.py  ← RAG + math reconstruction (Unit 2)
│   ├── validator.py          ← Math + format validation
│   ├── output_generator.py   ← JSON / Excel / image output
│   └── finetune.py           ← LoRA fine-tuning (Unit 4)
├── app.py                    ← Streamlit web application
├── demo.py                   ← Quick demo script
├── requirements.txt
├── data/
│   ├── vendor_db/            ← RAG vector store
│   └── training/             ← Fine-tuning datasets
├── models/                   ← Fine-tuned model checkpoints
└── outputs/                  ← Extracted results
```

---

## Validation Metrics

| Metric | Measured by |
|--------|-------------|
| Field Extraction F1 | Per-field precision/recall on SROIE dataset |
| Reconstruction Accuracy | % of inferred fields matching ground truth |
| Hallucination Rate | % of INFERRED fields that are incorrect |
| Math Consistency | % invoices with subtotal+tax=total |
| Language Coverage | F1 per language (EN/HI/DE/FR) |
| Processing Time | Seconds per invoice |
| Confidence Calibration | ECE score |

---

## Languages Supported

English, Hindi (Devanagari), German, French, Spanish, Chinese (Simplified), Arabic

---

## References

1. LlamaExtractor — Invoice Information Extraction (2025), arXiv:2510.15727
2. LMDX — Language Model-based Document Extraction (2024), ACL Findings
3. BLOCKIE — LLM-based Textual Segments (2025), arXiv:2505.13535
4. Prompt Engineering for LLM Document Extraction (2025), MDPI Electronics
5. DocLLM — Layout-Aware Generative Language Model (2024), arXiv
6. IDP-Based Automation Agent with GenAI (2024), ResearchGate
7. SmartScan — Multi-Agent OCR System (2025), IJFMR
8. Attention Is All You Need, Vaswani et al. (2017)
