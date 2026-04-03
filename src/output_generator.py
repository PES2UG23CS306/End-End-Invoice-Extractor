"""
Stage 7: Output Generator
Produces JSON, Excel, and annotated image outputs with confidence indicators.
"""

import json
import logging
from pathlib import Path
from datetime import datetime
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

SOURCE_COLORS = {
    "EXTRACTED":      "#2ECC71",   # Green
    "INFERRED":       "#F39C12",   # Orange
    "RECONSTRUCTED":  "#E74C3C",   # Red
    "LOW_CONFIDENCE": "#95A5A6",   # Gray
}


class OutputGenerator:
    def __init__(self, output_dir: str = "./outputs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save(self, result, image_path: str) -> dict:
        """Save all output formats and return paths."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"{result.invoice_id}_{ts}"
        paths = {}

        # ── 1. JSON Output ────────────────────────────────────────────────
        json_path = self.output_dir / f"{base_name}.json"
        self._save_json(result, json_path)
        paths["json"] = str(json_path)

        # ── 2. Excel Output ───────────────────────────────────────────────
        try:
            excel_path = self.output_dir / f"{base_name}.xlsx"
            self._save_excel(result, excel_path)
            paths["excel"] = str(excel_path)
        except ImportError:
            logger.warning("openpyxl not installed — skipping Excel output")

        # ── 3. Annotated Image ────────────────────────────────────────────
        try:
            img_path = self.output_dir / f"{base_name}_annotated.jpg"
            self._save_annotated_image(result, image_path, img_path)
            paths["annotated_image"] = str(img_path)
        except Exception as e:
            logger.warning(f"Annotated image failed: {e}")

        # ── 4. Confidence Report ──────────────────────────────────────────
        report_path = self.output_dir / f"{base_name}_report.txt"
        self._save_text_report(result, report_path)
        paths["text_report"] = str(report_path)

        logger.info(f"  Outputs saved: {list(paths.keys())}")
        return paths

    def _save_json(self, result, path: Path):
        output = {
            "invoice_id": result.invoice_id,
            "processing_time_seconds": result.processing_time_seconds,
            "language_detected": result.language_detected,
            "damage_severity": "high" if result.damaged_regions else "none",
            "damaged_regions_count": len(result.damaged_regions),
            "fields": {},
            "validation": result.validation_report,
            "errors": result.errors,
        }

        # Annotate each field with source and confidence
        for field_name, value in result.fields.items():
            output["fields"][field_name] = {
                "value": value,
                "source": result.field_sources.get(field_name, "EXTRACTED"),
                "confidence": round(float(result.confidence_scores.get(field_name, 0.0)) if not isinstance(result.confidence_scores.get(field_name, 0.0), list) else 0.9, 3),
            }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False, default=str)

    def _save_excel(self, result, path: Path):
        import openpyxl
        from openpyxl.styles import PatternFill, Font, Alignment, Border, Side

        wb = openpyxl.Workbook()

        # ── Sheet 1: Extracted Fields ─────────────────────────────────────
        ws = wb.active
        ws.title = "Invoice Fields"

        header_fill = PatternFill("solid", fgColor="1A1A2E")
        header_font = Font(bold=True, color="FFFFFF", size=11)
        thin = Border(
            left=Side(style="thin"), right=Side(style="thin"),
            top=Side(style="thin"), bottom=Side(style="thin")
        )

        headers = ["Field", "Value", "Source", "Confidence"]
        ws.append(headers)
        for col, h in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center")

        source_fills = {
            "EXTRACTED":      PatternFill("solid", fgColor="D5F5E3"),
            "INFERRED":       PatternFill("solid", fgColor="FDEBD0"),
            "RECONSTRUCTED":  PatternFill("solid", fgColor="FADBD8"),
            "LOW_CONFIDENCE": PatternFill("solid", fgColor="EAECEE"),
        }

        for field_name, value in result.fields.items():
            source = result.field_sources.get(field_name, "EXTRACTED")
            confidence = result.confidence_scores.get(field_name, 0.0)

            if isinstance(value, list):
                value = json.dumps(value, ensure_ascii=False)

            row = [field_name, value, source, f"{confidence:.1%}"]
            ws.append(row)
            fill = source_fills.get(source, source_fills["EXTRACTED"])
            for col in range(1, 5):
                cell = ws.cell(row=ws.max_row, column=col)
                cell.fill = fill
                cell.border = thin

        ws.column_dimensions["A"].width = 25
        ws.column_dimensions["B"].width = 40
        ws.column_dimensions["C"].width = 18
        ws.column_dimensions["D"].width = 14

        # ── Sheet 2: Line Items ────────────────────────────────────────────
        line_items = result.fields.get("line_items")
        if isinstance(line_items, list) and line_items:
            ws2 = wb.create_sheet("Line Items")
            if line_items and isinstance(line_items[0], dict):
                li_headers = list(line_items[0].keys())
                ws2.append(li_headers)
                for item in line_items:
                    ws2.append([item.get(h) for h in li_headers])

        # ── Sheet 3: Validation Report ─────────────────────────────────────
        ws3 = wb.create_sheet("Validation")
        ws3.append(["Check", "Result"])
        for check, result_val in result.validation_report.get("math_checks", {}).items():
            ws3.append([check, result_val])
        for check, result_val in result.validation_report.get("format_checks", {}).items():
            ws3.append([check, result_val])
        ws3.append(["", ""])
        ws3.append(["Warnings", ""])
        for w in result.validation_report.get("warnings", []):
            ws3.append(["", w])
        ws3.append(["Errors", ""])
        for e in result.validation_report.get("errors", []):
            ws3.append(["", e])

        wb.save(path)

    def _save_annotated_image(self, result, original_image_path: str, output_path: Path):
        """Draw damage regions and confidence annotations on the invoice image."""
        image = Image.open(original_image_path).convert("RGB")
        draw = ImageDraw.Draw(image, "RGBA")

        # Draw damaged regions
        for region in result.damaged_regions:
            x, y, w, h = region["x"], region["y"], region["w"], region["h"]
            rtype = region.get("type", "unknown")
            color_map = {
                "fold_crease_horizontal": (255, 165, 0, 80),
                "fold_crease_vertical":   (255, 165, 0, 80),
                "missing_content":        (255, 0, 0, 100),
                "occlusion":              (128, 0, 128, 80),
            }
            fill = color_map.get(rtype, (255, 0, 0, 60))
            draw.rectangle([x, y, x + w, y + h], fill=fill, outline=(255, 0, 0, 200), width=2)

        image.save(output_path, quality=95)

    def _save_text_report(self, result, path: Path):
        lines = [
            "=" * 60,
            "INVOICE EXTRACTION REPORT",
            "=" * 60,
            f"Invoice ID:        {result.invoice_id}",
            f"Language:          {result.language_detected}",
            f"Processing Time:   {result.processing_time_seconds}s",
            f"Damaged Regions:   {len(result.damaged_regions)}",
            "",
            "FIELD EXTRACTION SUMMARY",
            "-" * 60,
        ]

        for field_name, value in result.fields.items():
            source = result.field_sources.get(field_name, "EXTRACTED")
            conf = result.confidence_scores.get(field_name, 0.0)
            if isinstance(conf, list):

                conf = 0.9
            if value is not None:
                marker = {"EXTRACTED": "✓", "INFERRED": "~", "RECONSTRUCTED": "!", "LOW_CONFIDENCE": "?"}.get(source, "✓")
                lines.append(f"  [{marker}] {field_name:<30} {str(value):<25} ({source}, {conf:.0%})")

        lines += [
            "",
            "VALIDATION REPORT",
            "-" * 60,
        ]
        for check, val in result.validation_report.get("math_checks", {}).items():
            lines.append(f"  Math:   {check}: {val}")
        for check, val in result.validation_report.get("format_checks", {}).items():
            lines.append(f"  Format: {check}: {val}")
        for w in result.validation_report.get("warnings", []):
            lines.append(f"  WARN:   {w}")
        for e in result.validation_report.get("errors", []):
            lines.append(f"  ERROR:  {e}")

        lines += [
            "",
            "LEGEND",
            "-" * 60,
            "  [✓] EXTRACTED      — Field read directly from document",
            "  [~] INFERRED       — Field inferred from context/rules",
            "  [!] RECONSTRUCTED  — Field recovered from damaged region",
            "  [?] LOW_CONFIDENCE — Field dropped (confidence too low)",
            "=" * 60,
        ]

        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
