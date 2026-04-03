"""
Stage 5 & 6: Invoice Validator + Hallucination Guard

Validates extracted/reconstructed invoice fields:
- Mathematical consistency (subtotal + tax = total)
- Field format validation (dates, GST numbers, etc.)
- Cross-field logic checks
- Confidence-based hallucination filtering
"""

import re
import logging
from typing import Optional

logger = logging.getLogger(__name__)

TOLERANCE = 0.02  # 2% tolerance for floating point math


def _safe_float(v) -> Optional[float]:
    if v is None:
        return None
    try:
        return float(str(v).replace(",", "").replace("₹", "").replace("$", "").replace("€", "").strip())
    except Exception:
        return None


class InvoiceValidator:
    """
    Validates invoice fields and applies corrections where possible.

    Returns a validation_report dict with:
      - math_checks: pass/fail/corrected per equation
      - format_checks: validity of dates, IDs, GST numbers
      - math_corrections: auto-corrected field values
      - warnings: list of non-critical issues
      - errors: list of critical issues
    """

    def validate(self, fields: dict, field_sources: dict) -> dict:
        report = {
            "math_checks": {},
            "format_checks": {},
            "math_corrections": {},
            "warnings": [],
            "errors": [],
            "overall_valid": True,
        }

        # ── Math Check 1: subtotal + tax_amount ≈ total_amount ────────────
        subtotal = _safe_float(fields.get("subtotal"))
        tax = _safe_float(fields.get("tax_amount"))
        total = _safe_float(fields.get("total_amount"))
        discount = _safe_float(fields.get("discount_amount")) or 0.0

        if subtotal is not None and tax is not None and total is not None:
            expected_total = round(subtotal + tax - discount, 2)
            diff = abs(expected_total - total)
            relative_diff = diff / max(total, 0.01)

            if relative_diff <= TOLERANCE:
                report["math_checks"]["subtotal_plus_tax_equals_total"] = "PASS"
            else:
                report["math_checks"]["subtotal_plus_tax_equals_total"] = f"FAIL (expected {expected_total}, got {total})"
                # Auto-correct if EXTRACTED subtotal and tax but INFERRED/RECONSTRUCTED total
                if field_sources.get("total_amount") in ("INFERRED", "RECONSTRUCTED"):
                    report["math_corrections"]["total_amount"] = expected_total
                    report["warnings"].append(
                        f"total_amount corrected from {total} to {expected_total} via math"
                    )
                elif field_sources.get("subtotal") in ("INFERRED", "RECONSTRUCTED"):
                    corrected_subtotal = round(total - tax + discount, 2)
                    report["math_corrections"]["subtotal"] = corrected_subtotal
                    report["warnings"].append(
                        f"subtotal corrected from {subtotal} to {corrected_subtotal} via math"
                    )
                else:
                    report["errors"].append(
                        f"Math inconsistency: {subtotal} + {tax} - {discount} ≠ {total} (diff={diff:.2f})"
                    )
                    report["overall_valid"] = False

        elif subtotal is not None and tax is not None and total is None:
            # Compute total from subtotal + tax
            computed_total = round(subtotal + tax - discount, 2)
            report["math_corrections"]["total_amount"] = computed_total
            report["math_checks"]["subtotal_plus_tax_equals_total"] = f"COMPUTED total={computed_total}"

        elif total is not None and tax is not None and subtotal is None:
            computed_subtotal = round(total - tax + discount, 2)
            report["math_corrections"]["subtotal"] = computed_subtotal
            report["math_checks"]["subtotal_plus_tax_equals_total"] = f"COMPUTED subtotal={computed_subtotal}"

        # ── Math Check 2: tax_rate × subtotal ≈ tax_amount ───────────────
        tax_rate = _safe_float(fields.get("tax_rate_percent"))
        if tax_rate is not None and subtotal is not None and tax is not None:
            expected_tax = round(subtotal * tax_rate / 100, 2)
            diff = abs(expected_tax - tax)
            if diff / max(tax, 0.01) <= TOLERANCE:
                report["math_checks"]["tax_rate_consistency"] = "PASS"
            else:
                report["math_checks"]["tax_rate_consistency"] = f"FAIL (expected {expected_tax}, got {tax})"
                report["warnings"].append(f"Tax rate {tax_rate}% × subtotal {subtotal} = {expected_tax} ≠ {tax}")

        # ── Format Check: Invoice Number ──────────────────────────────────
        inv_num = fields.get("invoice_number")
        if inv_num:
            if re.match(r"^[A-Z0-9\-\/]{3,30}$", str(inv_num), re.IGNORECASE):
                report["format_checks"]["invoice_number"] = "VALID"
            else:
                report["format_checks"]["invoice_number"] = f"SUSPICIOUS: {inv_num}"
                report["warnings"].append(f"Unusual invoice number format: {inv_num}")
        else:
            report["format_checks"]["invoice_number"] = "MISSING"
            report["warnings"].append("Invoice number not found")

        # ── Format Check: GSTIN (India) ────────────────────────────────────
        gstin = fields.get("vendor_gstin")
        if gstin:
            gstin_pattern = r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z]{1}[1-9A-Z]{1}Z[0-9A-Z]{1}$"
            if re.match(gstin_pattern, str(gstin).strip().upper()):
                report["format_checks"]["vendor_gstin"] = "VALID"
            else:
                report["format_checks"]["vendor_gstin"] = f"INVALID FORMAT: {gstin}"
                report["warnings"].append(f"GSTIN format invalid: {gstin}")

        # ── Format Check: Dates ───────────────────────────────────────────
        for date_field in ["invoice_date", "due_date"]:
            date_val = fields.get(date_field)
            if date_val:
                try:
                    self._parse_date(str(date_val))
                    report["format_checks"][date_field] = "VALID"
                except Exception:
                    report["format_checks"][date_field] = f"UNPARSEABLE: {date_val}"
                    report["warnings"].append(f"Date field '{date_field}' may be incorrect: {date_val}")

        # ── Logical Check: due_date >= invoice_date ───────────────────────
        inv_date = fields.get("invoice_date")
        due_date_val = fields.get("due_date")
        if inv_date and due_date_val:
            try:
                d1 = self._parse_date(str(inv_date))
                d2 = self._parse_date(str(due_date_val))
                if d2 < d1:
                    report["warnings"].append(f"due_date ({due_date_val}) is before invoice_date ({inv_date})")
            except Exception:
                pass

        # ── Positivity Check ─────────────────────────────────────────────
        for numeric_field in ["subtotal", "tax_amount", "total_amount"]:
            val = _safe_float(fields.get(numeric_field))
            if val is not None and val < 0:
                report["errors"].append(f"Field '{numeric_field}' is negative: {val}")
                report["overall_valid"] = False

        logger.info(f"  Validation: {len(report['errors'])} errors, {len(report['warnings'])} warnings")
        return report

    def _parse_date(self, date_str: str):
        from datetime import datetime
        for fmt in ["%d/%m/%Y", "%m/%d/%Y", "%Y-%m-%d", "%d-%m-%Y", "%d.%m.%Y",
                    "%B %d, %Y", "%b %d, %Y", "%d %B %Y", "%d %b %Y"]:
            try:
                return datetime.strptime(date_str.strip(), fmt)
            except ValueError:
                continue
        raise ValueError(f"Cannot parse date: {date_str}")
