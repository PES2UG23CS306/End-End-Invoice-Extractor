import re
from copy import deepcopy
from typing import Any, Dict, List, Optional


class InvoiceReconstructionEngine:
    """
    Post-extraction correction layer for invoice fields.

    Responsibilities:
    - Normalize OCR-corrupted numeric values
    - Reconstruct subtotal, tax, discount, and total using math rules
    - Use line items when available
    - Produce a validation report
    """

    MONEY_FIELDS = {
        "subtotal",
        "tax_amount",
        "discount",
        "total_amount",
        "amount_due",
        "grand_total",
    }

    PERCENT_FIELDS = {
        "tax_rate_percent",
        "gst_percent",
        "vat_percent",
    }

    def __init__(self, math_tolerance: float = 1.0):
        self.math_tolerance = math_tolerance

    def reconstruct(
        self,
        fields: Dict[str, Any],
        field_sources: Optional[Dict[str, str]] = None,
        confidence_scores: Optional[Dict[str, float]] = None,
        damaged_regions: Optional[List[Any]] = None,
        line_items: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        fixed_fields = deepcopy(fields or {})
        fixed_sources = deepcopy(field_sources or {})
        fixed_conf = deepcopy(confidence_scores or {})

        damage_count = len(damaged_regions or [])
        damage_heavy = damage_count > 0

        self._normalize_numeric_fields(fixed_fields, fixed_sources, fixed_conf)

        inferred_subtotal = self._subtotal_from_line_items(line_items or [])
        current_subtotal = self._to_number(fixed_fields.get("subtotal"))

        if inferred_subtotal is not None:
            if current_subtotal is None or self._looks_suspicious_amount(current_subtotal, inferred_subtotal):
                fixed_fields["subtotal"] = self._format_amount(inferred_subtotal)
                fixed_sources["subtotal"] = "RECONSTRUCTED"
                fixed_conf["subtotal"] = max(fixed_conf.get("subtotal", 0.0), 0.93 if damage_heavy else 0.88)

        subtotal = self._to_number(fixed_fields.get("subtotal"))
        tax_rate = self._get_tax_rate(fixed_fields)
        tax_amount = self._get_tax_amount(fixed_fields)
        discount = self._get_discount(fixed_fields)
        total = self._get_total_amount(fixed_fields)

        if discount is None:
            discount = 0.0

        if subtotal is not None and tax_rate is not None:
            expected_tax = round(subtotal * tax_rate / 100.0, 2)
            if tax_amount is None or abs(expected_tax - tax_amount) > self.math_tolerance:
                fixed_fields["tax_amount"] = self._format_amount(expected_tax)
                fixed_sources["tax_amount"] = "RECONSTRUCTED"
                fixed_conf["tax_amount"] = max(fixed_conf.get("tax_amount", 0.0), 0.95 if damage_heavy else 0.90)
                tax_amount = expected_tax

        if subtotal is None and total is not None and tax_amount is not None:
            reconstructed_subtotal = round(total - tax_amount + discount, 2)
            fixed_fields["subtotal"] = self._format_amount(reconstructed_subtotal)
            fixed_sources["subtotal"] = "RECONSTRUCTED"
            fixed_conf["subtotal"] = max(fixed_conf.get("subtotal", 0.0), 0.90 if damage_heavy else 0.85)
            subtotal = reconstructed_subtotal

        if subtotal is not None and tax_amount is not None:
            expected_total = round(subtotal + tax_amount - discount, 2)
            if total is None or abs(expected_total - total) > self.math_tolerance:
                self._set_total_amount(fixed_fields, expected_total)
                total_key = self._get_existing_total_key(fixed_fields)
                fixed_sources[total_key] = "RECONSTRUCTED"
                fixed_conf[total_key] = max(fixed_conf.get(total_key, 0.0), 0.97 if damage_heavy else 0.92)
                total = expected_total

        if tax_rate is None and subtotal not in (None, 0) and tax_amount is not None:
            reconstructed_rate = round((tax_amount / subtotal) * 100.0, 2)
            self._set_tax_rate(fixed_fields, reconstructed_rate)
            rate_key = self._get_existing_tax_rate_key(fixed_fields)
            fixed_sources[rate_key] = "RECONSTRUCTED"
            fixed_conf[rate_key] = max(fixed_conf.get(rate_key, 0.0), 0.88 if damage_heavy else 0.82)
            tax_rate = reconstructed_rate

        validation_report = self._build_validation_report(fixed_fields)

        math_checks = validation_report.get("math_checks", {})
        if "subtotal_plus_tax_equals_total" in math_checks and "FAIL" in math_checks["subtotal_plus_tax_equals_total"]:
            subtotal = self._to_number(fixed_fields.get("subtotal"))
            tax_amount = self._get_tax_amount(fixed_fields)
            discount = self._get_discount(fixed_fields) or 0.0

            if subtotal is not None and tax_amount is not None:
                forced_total = round(subtotal + tax_amount - discount, 2)
                self._set_total_amount(fixed_fields, forced_total)
                total_key = self._get_existing_total_key(fixed_fields)
                fixed_sources[total_key] = "RECONSTRUCTED"
                fixed_conf[total_key] = max(fixed_conf.get(total_key, 0.0), 0.98)
                validation_report = self._build_validation_report(fixed_fields)

        return {
            "fields": fixed_fields,
            "field_sources": fixed_sources,
            "confidence_scores": fixed_conf,
            "validation_report": validation_report,
        }

    def _build_validation_report(self, fields: Dict[str, Any]) -> Dict[str, Any]:
        subtotal = self._to_number(fields.get("subtotal"))
        tax_amount = self._get_tax_amount(fields)
        tax_rate = self._get_tax_rate(fields)
        discount = self._get_discount(fields) or 0.0
        total = self._get_total_amount(fields)

        warnings: List[str] = []
        math_checks: Dict[str, str] = {}

        if not fields.get("invoice_number"):
            warnings.append("Invoice number not found")

        if subtotal is not None and tax_amount is not None and total is not None:
            expected_total = round(subtotal + tax_amount - discount, 2)
            if abs(expected_total - total) <= self.math_tolerance:
                math_checks["subtotal_plus_tax_equals_total"] = f"PASS (expected {expected_total:.2f}, got {total:.2f})"
            else:
                math_checks["subtotal_plus_tax_equals_total"] = f"FAIL (expected {expected_total:.2f}, got {total:.2f})"
        else:
            math_checks["subtotal_plus_tax_equals_total"] = "SKIP (missing values)"

        if subtotal not in (None, 0) and tax_amount is not None and tax_rate is not None:
            expected_tax = round(subtotal * tax_rate / 100.0, 2)
            if abs(expected_tax - tax_amount) <= self.math_tolerance:
                math_checks["tax_rate_consistency"] = f"PASS (expected {expected_tax:.2f}, got {tax_amount:.2f})"
            else:
                math_checks["tax_rate_consistency"] = f"FAIL (expected {expected_tax:.2f}, got {tax_amount:.2f})"
        else:
            math_checks["tax_rate_consistency"] = "SKIP (missing values)"

        return {
            "math_checks": math_checks,
            "warnings": warnings,
        }

    def _normalize_numeric_fields(
        self,
        fields: Dict[str, Any],
        sources: Dict[str, str],
        confidences: Dict[str, float],
    ) -> None:
        for key in list(fields.keys()):
            value = fields.get(key)
            if value is None:
                continue

            if key in self.MONEY_FIELDS:
                num = self._to_number(value)
                if num is not None:
                    pretty = self._format_amount(num)
                    if str(value) != pretty:
                        fields[key] = pretty
                        if key not in sources:
                            sources[key] = "RECONSTRUCTED"
                        confidences[key] = max(confidences.get(key, 0.0), 0.85)

            elif key in self.PERCENT_FIELDS:
                pct = self._to_percent(value)
                if pct is not None:
                    if float(pct).is_integer():
                        fields[key] = str(int(pct))
                    else:
                        fields[key] = str(round(pct, 2))

    def _to_percent(self, value: Any) -> Optional[float]:
        if value is None:
            return None

        text = str(value).strip().replace("%", "")
        text = text.replace(" ", "")
        text = re.sub(r"[^0-9.\-]", "", text)

        if not text:
            return None

        try:
            return float(text)
        except Exception:
            return None

    def _to_number(self, value: Any) -> Optional[float]:
        if value is None:
            return None

        if isinstance(value, (int, float)):
            return round(float(value), 2)

        text = str(value).strip()
        if not text:
            return None

        text = text.replace("₹", "")
        text = text.replace("$", "")
        text = text.replace("€", "")
        text = text.replace("£", "")
        text = text.replace("INR", "")
        text = text.replace("USD", "")
        text = text.replace("EUR", "")
        text = text.replace("GBP", "")
        text = text.replace(" ", "")

        text = re.sub(r"[^0-9,.\-]", "", text)

        if text in {"", ".", "-", "-.", ",", "-,"}:
            return None

        if "," in text and "." in text:
            if text.rfind(".") > text.rfind(","):
                text = text.replace(",", "")
            else:
                text = text.replace(".", "").replace(",", ".")

        elif "," in text and "." not in text:
            parts = text.split(",")
            if len(parts[-1]) == 2:
                text = "".join(parts[:-1]) + "." + parts[-1]
            elif len(parts[-1]) == 3 and len(parts) > 1:
                text = "".join(parts)
            else:
                text = text.replace(",", "")

        elif "." in text and "," not in text:
            parts = text.split(".")
            if len(parts) > 2:
                text = "".join(parts)
            elif len(parts) == 2:
                left, right = parts
                if len(right) == 3 and left.isdigit() and right.isdigit():
                    text = left + right
                elif len(right) == 2:
                    text = left + "." + right
                elif len(right) == 1:
                    text = left + "." + right
                else:
                    text = text.replace(".", "")

        try:
            return round(float(text), 2)
        except Exception:
            return None

    def _subtotal_from_line_items(self, line_items: List[Dict[str, Any]]) -> Optional[float]:
        if not line_items:
            return None

        amounts: List[float] = []

        for item in line_items:
            if not isinstance(item, dict):
                continue

            amount = self._to_number(item.get("amount"))
            qty = self._to_number(item.get("qty") or item.get("quantity"))
            unit_price = self._to_number(item.get("unit_price") or item.get("rate"))

            if amount is not None:
                amounts.append(amount)
                continue

            if qty is not None and unit_price is not None:
                amounts.append(round(qty * unit_price, 2))

        if not amounts:
            return None

        return round(sum(amounts), 2)

    def _format_amount(self, value: float) -> str:
        return f"{value:,.2f}"

    def _looks_suspicious_amount(self, observed: float, expected: float) -> bool:
        return abs(observed - expected) > self.math_tolerance

    def _get_tax_amount(self, fields: Dict[str, Any]) -> Optional[float]:
        for key in ["tax_amount", "gst_amount", "vat_amount"]:
            if key in fields:
                value = self._to_number(fields.get(key))
                if value is not None:
                    return value
        return None

    def _get_tax_rate(self, fields: Dict[str, Any]) -> Optional[float]:
        for key in ["tax_rate_percent", "gst_percent", "vat_percent"]:
            if key in fields:
                value = self._to_percent(fields.get(key))
                if value is not None:
                    return value
        return None

    def _get_discount(self, fields: Dict[str, Any]) -> Optional[float]:
        for key in ["discount", "discount_amount"]:
            if key in fields:
                value = self._to_number(fields.get(key))
                if value is not None:
                    return value
        return 0.0

    def _get_total_amount(self, fields: Dict[str, Any]) -> Optional[float]:
        for key in ["total_amount", "grand_total", "amount_due", "total_due"]:
            if key in fields:
                value = self._to_number(fields.get(key))
                if value is not None:
                    return value
        return None

    def _set_total_amount(self, fields: Dict[str, Any], value: float) -> None:
        key = self._get_existing_total_key(fields)
        fields[key] = self._format_amount(value)

    def _set_tax_rate(self, fields: Dict[str, Any], value: float) -> None:
        key = self._get_existing_tax_rate_key(fields)
        if float(value).is_integer():
            fields[key] = str(int(value))
        else:
            fields[key] = str(round(value, 2))

    def _get_existing_total_key(self, fields: Dict[str, Any]) -> str:
        for key in ["total_amount", "grand_total", "amount_due", "total_due"]:
            if key in fields:
                return key
        return "total_amount"

    def _get_existing_tax_rate_key(self, fields: Dict[str, Any]) -> str:
        for key in ["tax_rate_percent", "gst_percent", "vat_percent"]:
            if key in fields:
                return key
        return "tax_rate_percent"