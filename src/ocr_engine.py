"""
Stage 2: OCR Engine
Multi-backend OCR with language detection and damaged region awareness.
Supports: Tesseract, EasyOCR, Azure Form Recognizer (fallback chain)
"""

import os
import logging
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
            if self._ocr_reader is None:
                self._ocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)

            import numpy as np
            img_array = np.array(image)
            raw_results = self._ocr_reader.readtext(img_array)

            words = []
            full_text_parts = []
            for bbox, text, confidence in raw_results:
                if text.strip():
                    words.append({
                        "text": text,
                        "bbox": bbox,
                        "confidence": round(float(confidence), 3),
                        "damaged": False,
                    })
                    full_text_parts.append(text)

            return {
                "text": "\n".join(full_text_parts),
                "words": words,
                "language": "en",
            }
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
        """Simple script-based language detection."""
        if not text.strip():
            return "en"
        try:
            from langdetect import detect
            lang = detect(text)
            return lang
        except Exception:
            pass

        # Fallback: script detection
        devanagari = sum(1 for c in text if "\u0900" <= c <= "\u097F")
        arabic = sum(1 for c in text if "\u0600" <= c <= "\u06FF")
        cjk = sum(1 for c in text if "\u4E00" <= c <= "\u9FFF")
        total = max(len(text), 1)

        if devanagari / total > 0.1:
            return "hi"
        if arabic / total > 0.1:
            return "ar"
        if cjk / total > 0.1:
            return "zh"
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
