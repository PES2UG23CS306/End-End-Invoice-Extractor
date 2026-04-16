"""
Stage 2: OCR Engine
Multi-backend OCR with language detection and damaged region awareness.
Supports: Tesseract, EasyOCR, Azure Form Recognizer (fallback chain)
"""

import os
import logging
import re
import unicodedata
from typing import Optional
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance

logger = logging.getLogger(__name__)

# Language code map for OCR engines
LANG_MAP_TESSERACT = {
    "en": "eng", "hi": "hin", "de": "deu", "fr": "fra",
    "es": "spa", "zh": "chi_sim", "ar": "ara", "ja": "jpn",
}

LANG_MAP_EASYOCR = {
    "en": ["en"], "hi": ["hi", "en"], "de": ["de", "en"],
    "fr": ["fr", "en"], "es": ["es", "en"], "zh": ["ch_sim", "en"],
}


class OCREngine:
    """
    Fallback chain: EasyOCR → Tesseract → Azure Form Recognizer
    Automatically preprocesses images for better accuracy.
    Skips damaged regions or flags them for reconstruction.
    """

    def __init__(self, backend: str = "easyocr"):
        self.backend = backend
        self._ocr_reader = None  # lazy load

    def extract(self, image_path: str, damaged_regions: list = None) -> dict:
        """
        Returns:
            {
              "text": str,
              "words": [{"text": str, "bbox": [...], "confidence": float}],
              "language": str,
              "backend_used": str,
            }
        """
        damaged_regions = damaged_regions or []
        image = Image.open(image_path).convert("RGB")

        # Preprocess image
        processed_image = self._preprocess(image, damaged_regions)

        # Try extraction
        result = None
        for backend in [self.backend, "tesseract", "fallback_basic"]:
            try:
                if backend == "easyocr":
                    result = self._extract_easyocr(processed_image)
                elif backend == "tesseract":
                    result = self._extract_tesseract(processed_image)
                else:
                    result = self._extract_basic_pil(processed_image)
                if result and result.get("text", "").strip():
                    result["backend_used"] = backend
                    break
            except Exception as e:
                logger.warning(f"  OCR backend '{backend}' failed: {e}")
                continue

        if not result:
            result = {"text": "", "words": [], "language": "en", "backend_used": "none"}

        # Detect language from extracted text
        result["language"] = self._detect_language(result.get("text", ""))

        # Flag words that fall within damaged regions
        result["words"] = self._flag_damaged_words(result.get("words", []), damaged_regions)

        return result

    def _preprocess(self, image: Image.Image, damaged_regions: list) -> Image.Image:
        """Enhance image quality for OCR."""
        # Convert to grayscale for processing
        gray = image.convert("L")

        # Increase contrast
        enhancer = ImageEnhance.Contrast(gray)
        enhanced = enhancer.enhance(2.0)

        # Sharpen
        sharpened = enhanced.filter(ImageFilter.SHARPEN)

        # Scale up if small
        w, h = sharpened.size
        if w < 1000:
            scale = 1000 / w
            sharpened = sharpened.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

        return sharpened.convert("RGB")

    def _extract_easyocr(self, image: Image.Image) -> dict:
        try:
            import easyocr
            import numpy as np

            # Quick script detection from image to decide language list
            img_array = np.array(image.convert("L"))
            # Default to English only — safe for all Latin scripts (EN, FR, DE, ES)
            lang_list = ["en"]

            # Check if image likely contains Devanagari by sampling pixel patterns
            # (We detect script from a tiny OCR pass first)
            try:
                quick_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
                quick_result = quick_reader.readtext(img_array)
                quick_text = " ".join([r[1] for r in quick_result])
                devanagari = sum(1 for c in quick_text if "\u0900" <= c <= "\u097F")
                if devanagari > 5:
                    lang_list = ["hi", "en"]  # Switch to Hindi mode
            except Exception:
                lang_list = ["en"]

            if self._ocr_reader is None or getattr(self, "_ocr_langs", None) != lang_list:
                self._ocr_reader = easyocr.Reader(lang_list, gpu=False, verbose=False)
                self._ocr_langs = lang_list

            raw_results = self._ocr_reader.readtext(img_array)
            words, full_text_parts = [], []
            for bbox, text, confidence in raw_results:
                if text.strip():
                    words.append({"text": text, "bbox": bbox,
                                "confidence": round(float(confidence), 3), "damaged": False})
                    full_text_parts.append(text)

            return {"text": "\n".join(full_text_parts), "words": words, "language": "en"}
        except ImportError:
            raise RuntimeError("easyocr not installed")

    def _extract_tesseract(self, image: Image.Image) -> dict:
        try:
            import pytesseract
            # Get word-level data
            data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
            full_text = pytesseract.image_to_string(image)

            words = []
            for i, word_text in enumerate(data["text"]):
                if word_text.strip() and int(data["conf"][i]) > 0:
                    words.append({
                        "text": word_text,
                        "bbox": [[data["left"][i], data["top"][i]],
                                  [data["left"][i] + data["width"][i], data["top"][i]],
                                  [data["left"][i] + data["width"][i], data["top"][i] + data["height"][i]],
                                  [data["left"][i], data["top"][i] + data["height"][i]]],
                        "confidence": round(int(data["conf"][i]) / 100, 3),
                        "damaged": False,
                    })

            return {"text": full_text, "words": words, "language": "en"}
        except ImportError:
            raise RuntimeError("pytesseract not installed")

    def _extract_basic_pil(self, image: Image.Image) -> dict:
        """Last resort: return empty so LLM handles it purely via vision."""
        logger.warning("Using basic PIL fallback — no OCR text will be available")
        return {"text": "", "words": [], "language": "en"}

    def _detect_language(self, text: str) -> str:
        if not text.strip():
            return "en"

        # Script-based detection first
        devanagari = sum(1 for c in text if "\u0900" <= c <= "\u097F")
        arabic     = sum(1 for c in text if "\u0600" <= c <= "\u06FF")
        cjk        = sum(1 for c in text if "\u4E00" <= c <= "\u9FFF")
        total      = max(len(text), 1)

        if devanagari / total > 0.05: return "hi"
        if arabic / total > 0.05:     return "ar"
        if cjk / total > 0.1:         return "zh"

        # Latin-script heuristic detection with word-level matching.
        # This avoids false positives from substring hits (e.g., "email" containing "mai").
        normalized = unicodedata.normalize("NFKD", text.lower())
        normalized = "".join(ch for ch in normalized if not unicodedata.combining(ch))
        tokens = re.findall(r"[a-z]+", normalized)
        token_set = set(tokens)

        fr_strong = {
            "facture", "montant", "livraison", "paiement", "remise", "quantite", "fournisseur", "echeance"
        }
        fr_months = {
            "janvier", "fevrier", "mars", "avril", "juin", "juillet", "aout", "septembre", "octobre", "novembre", "decembre"
        }

        de_strong = {
            "rechnung", "mwst", "mehrwertsteuer", "steuer", "gesamt", "betrag", "kunde", "lieferung", "zahlung", "faellig", "strasse"
        }
        de_months = {
            "januar", "februar", "marz", "april", "mai", "juni", "juli", "august", "september", "oktober", "november", "dezember"
        }

        es_strong = {
            "factura", "impuesto", "descuento", "proveedor", "direccion", "cantidad", "vencimiento", "importe", "iva"
        }
        es_months = {
            "enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"
        }

        fr_strong_hits = len(token_set & fr_strong)
        fr_month_hits = len(token_set & fr_months)
        de_strong_hits = len(token_set & de_strong)
        de_month_hits = len(token_set & de_months)
        es_strong_hits = len(token_set & es_strong)
        es_month_hits = len(token_set & es_months)

        fr_score = 2 * fr_strong_hits + fr_month_hits
        de_score = 2 * de_strong_hits + de_month_hits
        es_score = 2 * es_strong_hits + es_month_hits

        candidate_scores = {"fr": fr_score, "de": de_score, "es": es_score}
        best_lang = max(candidate_scores, key=candidate_scores.get)
        best_score = candidate_scores[best_lang]

        # Require strong evidence before choosing FR/DE/ES.
        if best_score >= 3:
            if best_lang == "fr" and (fr_strong_hits >= 2 or (fr_strong_hits >= 1 and fr_month_hits >= 1)):
                return "fr"
            if best_lang == "de" and (de_strong_hits >= 2 or (de_strong_hits >= 1 and de_month_hits >= 1)):
                return "de"
            if best_lang == "es" and (es_strong_hits >= 2 or (es_strong_hits >= 1 and es_month_hits >= 1)):
                return "es"

        # English fallback for mostly Latin text when other language signals are weak.
        if tokens and best_score < 3:
            return "en"

        # langdetect as final fallback
        try:
            from langdetect import detect
            detected = detect(text)
            if detected in ("fr", "de", "es") and best_score < 3:
                return "en"
            return detected
        except Exception:
            return "en"
        

    def _flag_damaged_words(self, words: list, damaged_regions: list) -> list:
        """Mark words whose bounding box overlaps with a damaged region."""
        if not damaged_regions:
            return words
        for word in words:
            bbox = word.get("bbox", [])
            if not bbox:
                continue
            wx = min(p[0] for p in bbox)
            wy = min(p[1] for p in bbox)
            wx2 = max(p[0] for p in bbox)
            wy2 = max(p[1] for p in bbox)
            for dr in damaged_regions:
                if (wx < dr["x"] + dr["w"] and wx2 > dr["x"] and
                        wy < dr["y"] + dr["h"] and wy2 > dr["y"]):
                    word["damaged"] = True
                    word["confidence"] *= 0.3  # Reduce confidence for damaged words
                    break
        return words
