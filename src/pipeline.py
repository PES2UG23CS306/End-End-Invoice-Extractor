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
from .reconstruction_engine import InvoiceReconstructionEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class ExtractionResult:
    """Final structured output of the pipeline."""
    invoice_id: str
    fields: dict
    confidence_scores: dict
    field_sources: dict
    damaged_regions: list
    validation_report: dict
    processing_time_seconds: float
    language_detected: str
    raw_ocr_text: str
    errors: list = field(default_factory=list)


class InvoiceExtractionPipeline:
    """
    7-stage pipeline for robust invoice extraction,
    including partial/folded/damaged document reconstruction.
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
        self.reconstruction_engine = InvoiceReconstructionEngine()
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
        damage_severity = damage_report.get("severity", "none")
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

        # ── Stage 5: Reconstruction + Mathematical Validation ─────────────
        logger.info("Stage 5: Reconstruction + Mathematical Validation")

        recon_result = self.reconstruction_engine.reconstruct(
            fields=extracted_fields,
            field_sources=field_sources,
            confidence_scores=field_confidences,
            damaged_regions=damaged_regions,
            line_items=extracted_fields.get("line_items", []),
        )

        extracted_fields = recon_result["fields"]
        field_sources = recon_result["field_sources"]
        field_confidences = recon_result["confidence_scores"]
        validation_report = recon_result["validation_report"]

        logger.info(f"  Validation checks: {validation_report.get('math_checks', {})}")

        # Optional extra validator pass
        try:
            extra_validation = self.validator.validate(extracted_fields, field_sources)
            if extra_validation.get("warnings"):
                validation_report.setdefault("warnings", [])
                for warning in extra_validation["warnings"]:
                    if warning not in validation_report["warnings"]:
                        validation_report["warnings"].append(warning)
        except Exception as e:
            logger.warning(f"  Extra validator pass failed: {e}")

        # ── Stage 6: Hallucination Guard ───────────────────────────────────
        logger.info("Stage 6: Hallucination Guard")
        final_fields = {}
        for k, v in extracted_fields.items():
            confidence = field_confidences.get(k, 1.0)
            source = field_sources.get(k, "EXTRACTED")

            if isinstance(confidence, (int, float)) and confidence < 0.25 and source not in ("EXTRACTED", "RECONSTRUCTED"):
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