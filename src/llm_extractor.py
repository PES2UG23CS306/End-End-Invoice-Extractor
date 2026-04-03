"""
Stage 3: LLM Field Extractor
Unit 1 (LLMs) + Unit 2 (Prompt Engineering) + Unit 3 (Multimodal LLMs)

Uses structured prompts to extract invoice fields from:
  - OCR text (text-only mode)
  - Image + OCR text (multimodal mode via GPT-4o / Gemini Vision)

Also handles fine-tuned model inference (Unit 4).
"""

import os
import json
import base64
import re
import logging
from pathlib import Path
from typing import Optional
from PIL import Image
import io

logger = logging.getLogger(__name__)

# ── Invoice Schema ────────────────────────────────────────────────────────────
INVOICE_FIELDS = [
    "vendor_name",
    "vendor_address",
    "vendor_gstin",
    "vendor_email",
    "invoice_number",
    "invoice_date",
    "due_date",
    "bill_to_name",
    "bill_to_address",
    "bill_to_gstin",
    "line_items",          # list of {description, qty, unit_price, amount}
    "subtotal",
    "tax_rate_percent",
    "tax_amount",
    "discount_amount",
    "total_amount",
    "currency",
    "payment_terms",
    "bank_account_number",
    "payment_method",
]

# ── Prompt Templates ──────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert invoice data extraction system.
You extract structured information from invoices, including multi-language documents (English, Hindi, German, French, Spanish, Chinese, Arabic).

Rules:
1. Extract ONLY what is clearly visible or confidently inferred from context.
2. For missing/damaged fields, output null — do NOT guess without evidence.
3. For numeric fields (subtotal, tax_amount, total_amount), output raw numbers without currency symbols.
4. For line_items, output a JSON array of objects with keys: description, qty, unit_price, amount.
5. Return ONLY valid JSON matching the schema — no markdown, no explanation.
6. Mark your confidence: for each field, a score 0.0–1.0 in a parallel "_confidence" object.
"""

EXTRACTION_PROMPT_TEMPLATE = """Extract all invoice fields from the following document.

Language detected: {language}
Damaged/obscured regions detected: {damage_description}

OCR Text (may have errors in damaged regions):
---
{ocr_text}
---

Return a JSON object with exactly these keys:
{field_list}

And a parallel object "_confidence" with the same keys, each mapping to a float 0.0–1.0.

Example format:
{{
  "vendor_name": "Acme Corp",
  "invoice_number": "INV-2024-001",
  ...all other fields...,
  "_confidence": {{
    "vendor_name": 0.98,
    "invoice_number": 0.95,
    ...
  }}
}}

If a field is missing or illegible, use null (confidence 0.0).
"""

MULTIMODAL_PROMPT_TEMPLATE = """You are analyzing an invoice image. {damage_note}

Extract ALL visible invoice fields and return structured JSON.
For fields in damaged/folded areas, use context clues (visible neighboring text, math relationships, vendor patterns) to make a best inference — but flag low confidence.

Required fields: {field_list}

Return JSON with the fields above + a "_confidence" object (0.0–1.0 per field).
Damaged/inferred fields should have confidence < 0.7.
"""


class LLMExtractor:
    """
    Extracts invoice fields using:
    - OpenAI GPT-4o (text + multimodal)
    - Google Gemini 1.5 Pro (text + multimodal)
    - Local fine-tuned model via HuggingFace (Unit 4)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o",
        use_finetuned: bool = False,
        finetuned_model_path: Optional[str] = None,
    ):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.model = model
        self.use_finetuned = use_finetuned
        self.finetuned_model_path = finetuned_model_path
        self._finetuned_pipeline = None

    def extract(
        self,
        image_path: str,
        ocr_text: str,
        language: str = "en",
        damaged_regions: list = None,
    ) -> tuple[dict, dict]:
        """
        Returns: (fields_dict, confidence_dict)
        """
        damaged_regions = damaged_regions or []
        damage_description = self._describe_damage(damaged_regions)

        # Try fine-tuned model first if configured (Unit 4)
        if self.use_finetuned and self.finetuned_model_path:
            try:
                return self._extract_finetuned(ocr_text, language)
            except Exception as e:
                logger.warning(f"Fine-tuned model failed, falling back: {e}")

        # Try multimodal LLM (Unit 3)
        if self.api_key and damaged_regions:
            try:
                return self._extract_multimodal(image_path, ocr_text, language, damage_description)
            except Exception as e:
                logger.warning(f"Multimodal extraction failed: {e}")

        # Text-only LLM extraction (Unit 1 + 2)
        if self.api_key:
            try:
                return self._extract_text_llm(ocr_text, language, damage_description)
            except Exception as e:
                logger.warning(f"LLM text extraction failed: {e}")

        # Regex-based fallback (no API)
        logger.info("  Using regex fallback extractor (no API key)")
        return self._extract_regex(ocr_text)

    def _extract_multimodal(self, image_path, ocr_text, language, damage_description) -> tuple:
        """GPT-4o / Gemini Vision multimodal extraction."""
        damage_note = (
            f"NOTE: This invoice has damage/folds in {len(damage_description)} area(s). "
            "Use context and math relationships to infer missing values."
            if damage_description else "The invoice appears undamaged."
        )

        prompt = MULTIMODAL_PROMPT_TEMPLATE.format(
            damage_note=damage_note,
            field_list=", ".join(INVOICE_FIELDS),
        )

        # Encode image
        with open(image_path, "rb") as f:
            image_b64 = base64.b64encode(f.read()).decode("utf-8")

        image = Image.open(image_path)
        media_type = "image/jpeg" if str(image_path).lower().endswith(".jpg") else "image/png"

        if "gpt" in self.model.lower():
            return self._call_openai_vision(image_b64, prompt, ocr_text, media_type)
        elif "gemini" in self.model.lower():
            return self._call_gemini_vision(image_b64, prompt, ocr_text, media_type)
        else:
            raise ValueError(f"Unknown model for multimodal: {self.model}")

    def _call_openai_vision(self, image_b64, prompt, ocr_text, media_type) -> tuple:
        from openai import OpenAI
        client = OpenAI(api_key=self.api_key)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{media_type};base64,{image_b64}", "detail": "high"},
                    },
                    {"type": "text", "text": prompt + f"\n\nOCR text for reference:\n{ocr_text[:3000]}"},
                ],
            },
        ]

        response = client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=2000,
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content
        return self._parse_llm_response(raw)

    def _call_gemini_vision(self, image_b64, prompt, ocr_text, media_type) -> tuple:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=self.api_key)

        full_prompt = SYSTEM_PROMPT + "\n\n" + prompt + f"\n\nOCR text:\n{ocr_text[:3000]}"

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Part.from_bytes(data=base64.b64decode(image_b64), mime_type=media_type),
                full_prompt,
            ]
        )
        return self._parse_llm_response(response.text)

    def _extract_text_llm(self, ocr_text, language, damage_description) -> tuple:
        """Text-only LLM extraction."""
        prompt = EXTRACTION_PROMPT_TEMPLATE.format(
            language=language,
            damage_description=damage_description or "None detected",
            ocr_text=ocr_text[:4000],
            field_list=json.dumps(INVOICE_FIELDS, indent=2),
        )

        if "gpt" in self.model.lower():
            from openai import OpenAI
            client = OpenAI(api_key=self.api_key)
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=2000,
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            raw = response.choices[0].message.content
        elif "gemini" in self.model.lower():
            from google import genai
            client = genai.Client(api_key=self.api_key)
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=SYSTEM_PROMPT + "\n\n" + prompt
            )   
            raw = response.text
        else:
            raise ValueError(f"Unsupported model: {self.model}")

        return self._parse_llm_response(raw)

    def _extract_finetuned(self, ocr_text: str, language: str) -> tuple:
        """
        Unit 4: Fine-tuned model inference using HuggingFace PEFT/LoRA.
        The model was fine-tuned on masked invoice datasets.
        """
        if self._finetuned_pipeline is None:
            from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
            from peft import PeftModel

            logger.info(f"  Loading fine-tuned model from {self.finetuned_model_path}")
            base_model = "microsoft/phi-3-mini-4k-instruct"
            tokenizer = AutoTokenizer.from_pretrained(base_model)
            base = AutoModelForCausalLM.from_pretrained(base_model)
            model = PeftModel.from_pretrained(base, self.finetuned_model_path)
            self._finetuned_pipeline = pipeline(
                "text-generation", model=model, tokenizer=tokenizer, max_new_tokens=1024
            )

        prompt = f"""<|system|>
{SYSTEM_PROMPT}
<|user|>
Extract invoice fields from this OCR text (language: {language}):
{ocr_text[:2000]}
Return JSON only.
<|assistant|>"""

        output = self._finetuned_pipeline(prompt)[0]["generated_text"]
        # Extract only the assistant part
        assistant_part = output.split("<|assistant|>")[-1].strip()
        return self._parse_llm_response(assistant_part)

    def _extract_regex(self, ocr_text: str) -> tuple:
        """
        Regex-based fallback — no API required.
        Used for demo/testing without API keys.
        """
        fields = {f: None for f in INVOICE_FIELDS}
        confidences = {f: 0.0 for f in INVOICE_FIELDS}

        patterns = {
            "invoice_number": r"(?i)invoice\s*(?:no|number|#)[:\s]*([A-Z0-9\-/]+)",
            "invoice_date": r"(?i)(?:invoice\s*)?date[:\s]*(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})",
            "due_date": r"(?i)due\s*date[:\s]*(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})",
            "vendor_name": r"(?i)(?:from|sold\s*by|vendor)[:\s]*([A-Za-z\s&.,]+?)(?:\n|$)",
            "vendor_gstin": r"(?i)GSTIN[:\s]*([0-9A-Z]{15})",
            "total_amount": r"(?i)(?:total|grand\s*total|amount\s*due)[:\s]*(?:[₹$€£,\s]*)(\d[\d,]*\.?\d*)",
            "subtotal": r"(?i)(?:subtotal|sub-total)[:\s]*(?:[₹$€£,\s]*)(\d[\d,]*\.?\d*)",
            "tax_amount": r"(?i)(?:tax|gst|vat|cgst|sgst)[:\s]*(?:[₹$€£,\s]*)(\d[\d,]*\.?\d*)",
            "tax_rate_percent": r"(?i)(?:tax|gst|vat)\s*@?\s*(\d+\.?\d*)%",
            "currency": r"(₹|USD|EUR|GBP|INR|\$|€|£)",
            "payment_terms": r"(?i)(?:payment\s*terms?|due\s*in)[:\s]*(.{5,50}?)(?:\n|$)",
        }

        for field_name, pattern in patterns.items():
            match = re.search(pattern, ocr_text)
            if match:
                value = match.group(1).strip()
                fields[field_name] = value
                confidences[field_name] = 0.75  # Regex confidence is moderate

        # Currency detection from amounts
        if fields.get("currency") is None:
            if "₹" in ocr_text or "INR" in ocr_text:
                fields["currency"] = "INR"
                confidences["currency"] = 0.9
            elif "$" in ocr_text or "USD" in ocr_text:
                fields["currency"] = "USD"
                confidences["currency"] = 0.9
            elif "€" in ocr_text or "EUR" in ocr_text:
                fields["currency"] = "EUR"
                confidences["currency"] = 0.9

        return fields, confidences

    def _parse_llm_response(self, raw: str) -> tuple:
        """Parse JSON from LLM response, extract fields and confidences."""
        # Strip markdown fences if present
        
        raw = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # Try to find JSON object in the response
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group())
                except Exception:
                    data = {}
            else:
                data = {}

        confidences = data.pop("_confidence", {})
        fields = {}
        for f in INVOICE_FIELDS:
            fields[f] = data.get(f)
            if f not in confidences:
                confidences[f] = 0.9 if fields[f] is not None else 0.0

        return fields, confidences

    def _describe_damage(self, damaged_regions: list) -> str:
        if not damaged_regions:
            return ""
        types = list(set(r["type"] for r in damaged_regions))
        return f"{len(damaged_regions)} region(s) of type: {', '.join(types)}"
