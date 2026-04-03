"""
End-to-End Multi-Language Invoice Extractor
Main Pipeline Orchestrator

Covers all 4 GenAI Units:
  Unit 1 - LLMs (GPT-4o / Gemini for extraction)
  Unit 2 - Prompt Engineering + RAG (vendor DB, field reconstruction)
  Unit 3 - Multimodal LLMs + Agents (damage detection, multi-agent validation)
  Unit 4 - Fine-tuning hooks (LoRA fine-tuned model integration)
"""

import os
import json
import time
import base64
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
from PIL import Image

from .damage_detector import DamageDetector
from .ocr_engine import OCREngine
from .llm_extractor import LLMExtractor
from .rag_reconstructor import RAGReconstructor
from .validator import InvoiceValidator
from .output_generator import OutputGenerator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class ExtractionResult:
    """Final structured output of the pipeline."""
    invoice_id: str
    fields: dict                          # extracted/inferred fields
    confidence_scores: dict               # per-field confidence 0.0-1.0
    field_sources: dict                   # "EXTRACTED" | "INFERRED" | "RECONSTRUCTED"
    damaged_regions: list                 # bounding boxes of detected damage
    validation_report: dict               # math checks, cross-field checks
    processing_time_seconds: float
    language_detected: str
    raw_ocr_text: str
    errors: list = field(default_factory=list)


class InvoiceExtractionPipeline:
    """
    7-stage pipeline for robust invoice extraction,
    including partial/folded/damaged document reconstruction.

    Stage 1: Preprocessing & Damage Detection
    Stage 2: OCR Extraction
    Stage 3: LLM Field Extraction (Prompt Engineering)
    Stage 4: RAG-based Missing Field Reconstruction
    Stage 5: Mathematical & Logical Validation
    Stage 6: Hallucination Guard + Confidence Scoring
    Stage 7: Output Generation
    """

    def __init__(self, config: dict):
        self.config = config
        self.damage_detector = DamageDetector()
        self.ocr_engine = OCREngine(config.get("ocr_backend", "tesseract"))
        self.llm_extractor = LLMExtractor(
            api_key=config.get("openai_api_key") or config.get("google_api_key"),
            model=config.get("llm_model", "gpt-4o"),
            use_finetuned=config.get("use_finetuned_model", False),
            finetuned_model_path=config.get("finetuned_model_path"),
        )
        self.rag_reconstructor = RAGReconstructor(
            vector_store_path=config.get("vector_store_path", "./data/vendor_db"),
        )
        self.validator = InvoiceValidator()
        self.output_generator = OutputGenerator(
            output_dir=config.get("output_dir", "./outputs")
        )

    def run(self, image_path: str, invoice_id: Optional[str] = None) -> ExtractionResult:
        start_time = time.time()
        invoice_id = invoice_id or Path(image_path).stem
        logger.info(f"Starting pipeline for: {invoice_id}")

        errors = []

        # ── Stage 1: Damage Detection ──────────────────────────────────────
        logger.info("Stage 1: Damage Detection")
        image = Image.open(image_path).convert("RGB")
        damage_report = self.damage_detector.analyze(image)
        damaged_regions = damage_report.get("damaged_regions", [])
        damage_severity = damage_report.get("severity", "none")  # none | low | medium | high
        logger.info(f"  Damage severity: {damage_severity}, regions: {len(damaged_regions)}")

        # ── Stage 2: OCR ───────────────────────────────────────────────────
        logger.info("Stage 2: OCR Extraction")
        ocr_result = self.ocr_engine.extract(image_path, damaged_regions)
        raw_text = ocr_result["text"]
        language = ocr_result.get("language", "en")
        logger.info(f"  Language detected: {language}, chars extracted: {len(raw_text)}")

        # ── Stage 3: LLM Field Extraction ─────────────────────────────────
        logger.info("Stage 3: LLM Field Extraction (Prompt Engineering)")
        extracted_fields, field_confidences = self.llm_extractor.extract(
            image_path=image_path,
            ocr_text=raw_text,
            language=language,
            damaged_regions=damaged_regions,
        )
        field_sources = {k: "EXTRACTED" for k in extracted_fields}
        logger.info(f"  Fields extracted: {list(extracted_fields.keys())}")

        # ── Stage 4: RAG Reconstruction for Missing Fields ─────────────────
        logger.info("Stage 4: RAG Reconstruction")
        missing_fields = [
            k for k, v in extracted_fields.items()
            if v is None or str(v).strip() in ("", "null", "N/A", "MISSING")
        ]
        if missing_fields:
            logger.info(f"  Missing fields to reconstruct: {missing_fields}")
            reconstructed = self.rag_reconstructor.reconstruct(
                known_fields=extracted_fields,
                missing_field_names=missing_fields,
                image_path=image_path,
                damage_severity=damage_severity,
            )
            for field_name, value in reconstructed.items():
                extracted_fields[field_name] = value["value"]
                field_confidences[field_name] = value["confidence"]
                field_sources[field_name] = "RECONSTRUCTED" if damage_severity != "none" else "INFERRED"
        else:
            logger.info("  No missing fields detected — skipping RAG reconstruction")

        # ── Stage 5: Mathematical Validation ──────────────────────────────
        logger.info("Stage 5: Mathematical & Logical Validation")
        validation_report = self.validator.validate(extracted_fields, field_sources)
        if validation_report.get("math_corrections"):
            for field_name, corrected_value in validation_report["math_corrections"].items():
                extracted_fields[field_name] = corrected_value
                field_sources[field_name] = "INFERRED"
                field_confidences[field_name] = 0.85
                logger.info(f"  Math correction applied: {field_name} = {corrected_value}")

        # ── Stage 6: Hallucination Guard ───────────────────────────────────
        logger.info("Stage 6: Hallucination Guard")
        final_fields = {}
        for k, v in extracted_fields.items():
            confidence = field_confidences.get(k, 1.0)
            source = field_sources.get(k, "EXTRACTED")
            if isinstance(confidence, (int, float)) and confidence < 0.4 and source != "EXTRACTED":
                final_fields[k] = None
                field_sources[k] = "LOW_CONFIDENCE"
                errors.append(f"Field '{k}' dropped: confidence {confidence:.2f} too low")
            else:
                final_fields[k] = v

        # ── Stage 7: Output ────────────────────────────────────────────────
        logger.info("Stage 7: Output Generation")
        elapsed = round(time.time() - start_time, 2)

        result = ExtractionResult(
            invoice_id=invoice_id,
            fields=final_fields,
            confidence_scores=field_confidences,
            field_sources=field_sources,
            damaged_regions=damaged_regions,
            validation_report=validation_report,
            processing_time_seconds=elapsed,
            language_detected=language,
            raw_ocr_text=raw_text,
            errors=errors,
        )

        self.output_generator.save(result, image_path)
        logger.info(f"Pipeline complete in {elapsed}s")
        return result
