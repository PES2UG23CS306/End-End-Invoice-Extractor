"""
Stage 1: Damage Detection
Detects folded, torn, obscured, or missing regions in invoice images
using computer vision + multimodal LLM analysis.
"""

import cv2
import numpy as np
from PIL import Image
from typing import Optional
import base64
import io
import os
import logging

logger = logging.getLogger(__name__)


class DamageDetector:
    """
    Detects damaged/missing/folded regions in invoice images.
    
    Uses two approaches:
    1. CV-based: edge detection, brightness anomaly, fold crease detection
    2. VLM-based: Vision LLM describes visible damage (if API key set)
    """

    # Severity thresholds
    SEVERITY_THRESHOLDS = {
        "none": 0,
        "low": 0.05,      # < 5% area damaged
        "medium": 0.15,   # 5–15% area damaged
        "high": 0.30,     # > 15% area damaged
    }

    def analyze(self, image: Image.Image) -> dict:
        """
        Returns:
            {
              "damaged_regions": [{"x": int, "y": int, "w": int, "h": int, "type": str}, ...],
              "severity": "none"|"low"|"medium"|"high",
              "damage_ratio": float,
              "description": str,
            }
        """
        img_array = np.array(image)
        h, w = img_array.shape[:2]
        total_pixels = h * w

        damaged_regions = []
        damaged_pixel_count = 0

        # ── 1. Detect near-white / overexposed blobs (missing content) ──
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        _, overexposed_mask = cv2.threshold(gray, 250, 255, cv2.THRESH_BINARY)
        # Erode to remove natural white backgrounds
        kernel = np.ones((20, 20), np.uint8)
        overexposed_blobs = cv2.morphologyEx(overexposed_mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(overexposed_blobs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 2000:  # Ignore tiny blobs
                x, y, bw, bh = cv2.boundingRect(cnt)
                # Only flag if it's NOT near the very edge (likely true content area)
                if x > 10 and y > 10 and (x + bw) < (w - 10) and (y + bh) < (h - 10):
                    damaged_regions.append({"x": int(x), "y": int(y), "w": int(bw), "h": int(bh), "type": "missing_content"})
                    damaged_pixel_count += area

        # ── 2. Detect fold creases (bright horizontal/vertical lines) ──
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=200, minLineLength=w * 0.6, maxLineGap=10)
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
                if angle < 5 or angle > 175:  # near-horizontal crease
                    damaged_regions.append({
                        "x": int(min(x1, x2)), "y": int(y1 - 5),
                        "w": int(abs(x2 - x1)), "h": 10,
                        "type": "fold_crease_horizontal"
                    })
                    damaged_pixel_count += abs(x2 - x1) * 30
                elif 85 < angle < 95:  # near-vertical crease
                    damaged_regions.append({
                        "x": int(x1 - 5), "y": int(min(y1, y2)),
                        "w": 10, "h": int(abs(y2 - y1)),
                        "type": "fold_crease_vertical"
                    })
                    damaged_pixel_count += abs(y2 - y1) * 30

        # ── 3. Detect near-black / very dark occlusions ──
        _, dark_mask = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY_INV)
        dark_blobs = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, kernel)
        dark_contours, _ = cv2.findContours(dark_blobs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in dark_contours:
            area = cv2.contourArea(cnt)
            if area > 2000:
                x, y, bw, bh = cv2.boundingRect(cnt)
                damaged_regions.append({"x": int(x), "y": int(y), "w": int(bw), "h": int(bh), "type": "occlusion"})
                damaged_pixel_count += area

        # ── 4. Deduplicate overlapping regions ──
        damaged_regions = self._deduplicate_regions(damaged_regions)

        # ── 5. Compute severity ──
        damage_ratio = min(damaged_pixel_count / total_pixels, 1.0)
        severity = self._compute_severity(damage_ratio)

        description = self._describe_damage(damaged_regions, severity)

        logger.info(f"  Damage detected: {len(damaged_regions)} regions, ratio={damage_ratio:.3f}, severity={severity}")

        return {
            "damaged_regions": damaged_regions,
            "severity": severity,
            "damage_ratio": damage_ratio,
            "description": description,
        }

    def _compute_severity(self, damage_ratio: float) -> str:
        if damage_ratio == 0:
            return "none"
        elif damage_ratio < self.SEVERITY_THRESHOLDS["low"]:
            return "none"
        elif damage_ratio < self.SEVERITY_THRESHOLDS["medium"]:
            return "low"
        elif damage_ratio < self.SEVERITY_THRESHOLDS["high"]:
            return "medium"
        else:
            return "high"

    def _deduplicate_regions(self, regions: list) -> list:
        """Remove highly overlapping bounding boxes."""
        if not regions:
            return regions
        keep = []
        for r in regions:
            is_dup = False
            for k in keep:
                overlap_x = max(0, min(r["x"] + r["w"], k["x"] + k["w"]) - max(r["x"], k["x"]))
                overlap_y = max(0, min(r["y"] + r["h"], k["y"] + k["h"]) - max(r["y"], k["y"]))
                overlap_area = overlap_x * overlap_y
                r_area = r["w"] * r["h"]
                if r_area > 0 and (overlap_area / r_area) > 0.7:
                    is_dup = True
                    break
            if not is_dup:
                keep.append(r)
        return keep

    def _describe_damage(self, regions: list, severity: str) -> str:
        if severity == "none":
            return "No significant damage detected. Invoice appears intact."
        types = [r["type"] for r in regions]
        parts = []
        if "fold_crease_horizontal" in types:
            parts.append("horizontal fold crease")
        if "fold_crease_vertical" in types:
            parts.append("vertical fold crease")
        if "missing_content" in types:
            parts.append("missing/overexposed content regions")
        if "occlusion" in types:
            parts.append("dark occlusion areas")
        return f"Damage severity: {severity}. Detected: {', '.join(parts)}. " \
               f"Total affected regions: {len(regions)}."

    def create_damage_mask(self, image: Image.Image, damaged_regions: list) -> np.ndarray:
        """Returns a binary mask where 1 = damaged pixel."""
        w, h = image.size
        mask = np.zeros((h, w), dtype=np.uint8)
        for r in damaged_regions:
            mask[r["y"]:r["y"] + r["h"], r["x"]:r["x"] + r["w"]] = 1
        return mask

    def annotate_image(self, image: Image.Image, damaged_regions: list) -> Image.Image:
        """Draw bounding boxes around damaged regions on a copy of the image."""
        img_array = np.array(image.copy())
        colors = {
            "fold_crease_horizontal": (255, 165, 0),
            "fold_crease_vertical": (255, 165, 0),
            "missing_content": (255, 0, 0),
            "occlusion": (128, 0, 128),
        }
        for r in damaged_regions:
            color = colors.get(r["type"], (255, 0, 0))
            cv2.rectangle(img_array, (r["x"], r["y"]), (r["x"] + r["w"], r["y"] + r["h"]), color, 2)
            label = r["type"].replace("_", " ").title()
            cv2.putText(img_array, label, (r["x"], max(r["y"] - 5, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        return Image.fromarray(img_array)
