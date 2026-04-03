"""
Stage 4: RAG-based Missing Field Reconstructor
Unit 2 (RAG) + Unit 3 (Agentic reasoning)

Reconstructs missing/damaged invoice fields using:
1. Vector similarity search over past invoices (vendor DB)
2. Math relationships (subtotal + tax = total)
3. Multimodal LLM inference on damaged image regions
4. Context-driven LLM reasoning over known fields
"""

import os
import json
import logging
import re
from typing import Optional
from pathlib import Path

logger = logging.getLogger(__name__)

# Fields with mathematical relationships
MATH_RELATIONSHIPS = {
    "total_amount": lambda f: _safe_add(f.get("subtotal"), f.get("tax_amount")),
    "tax_amount": lambda f: _safe_mult(f.get("subtotal"), _percent(f.get("tax_rate_percent"))),
    "subtotal": lambda f: _safe_sub(f.get("total_amount"), f.get("tax_amount")),
}

def _safe_float(v):
    if v is None:
        return None
    try:
        return float(str(v).replace(",", "").strip())
    except Exception:
        return None

def _safe_add(a, b):
    a, b = _safe_float(a), _safe_float(b)
    return round(a + b, 2) if a is not None and b is not None else None

def _safe_sub(a, b):
    a, b = _safe_float(a), _safe_float(b)
    return round(a - b, 2) if a is not None and b is not None else None

def _safe_mult(a, b):
    a, b = _safe_float(a), _safe_float(b)
    return round(a * b, 2) if a is not None and b is not None else None

def _percent(v):
    f = _safe_float(v)
    return f / 100 if f is not None else None


class RAGReconstructor:
    """
    Reconstructs missing invoice fields using a multi-strategy approach:
    
    Strategy 1: Math reconstruction (deterministic, highest confidence)
    Strategy 2: RAG similarity (vector search over past invoices)
    Strategy 3: LLM reasoning (context-driven inference from known fields)
    """

    def __init__(self, vector_store_path: str = "./data/vendor_db"):
        self.vector_store_path = Path(vector_store_path)
        self._embedder = None
        self._index = None
        self._invoice_records = []
        self._store_loaded = False

    def reconstruct(
        self,
        known_fields: dict,
        missing_field_names: list,
        image_path: str = None,
        damage_severity: str = "none",
    ) -> dict:
        """
        Returns dict: {field_name: {"value": ..., "confidence": float, "strategy": str}}
        """
        results = {}

        for field_name in missing_field_names:
            value, confidence, strategy = None, 0.0, "none"

            # ── Strategy 1: Math Reconstruction ──────────────────────────
            if field_name in MATH_RELATIONSHIPS:
                computed = MATH_RELATIONSHIPS[field_name](known_fields)
                if computed is not None:
                    value = computed
                    confidence = 0.92
                    strategy = "math_reconstruction"
                    logger.info(f"  [{field_name}] Math reconstruction → {value} (conf={confidence})")

            # ── Strategy 2: RAG Similarity ────────────────────────────────
            if value is None:
                rag_result = self._rag_lookup(known_fields, field_name)
                if rag_result and rag_result["confidence"] > 0.5:
                    value = rag_result["value"]
                    confidence = rag_result["confidence"] * 0.8  # discount for RAG
                    strategy = "rag_similarity"
                    logger.info(f"  [{field_name}] RAG lookup → {value} (conf={confidence:.2f})")

            # ── Strategy 3: LLM Context Reasoning ────────────────────────
            if value is None:
                llm_result = self._llm_context_reasoning(known_fields, field_name, damage_severity)
                if llm_result:
                    value = llm_result["value"]
                    confidence = llm_result["confidence"]
                    strategy = "llm_reasoning"
                    logger.info(f"  [{field_name}] LLM reasoning → {value} (conf={confidence:.2f})")

            if value is not None:
                results[field_name] = {
                    "value": value,
                    "confidence": round(confidence, 3),
                    "strategy": strategy,
                }
            else:
                logger.info(f"  [{field_name}] Could not reconstruct — all strategies failed")

        return results

    def _rag_lookup(self, known_fields: dict, target_field: str) -> Optional[dict]:
        """
        Search vector store of past invoices for similar entries.
        Returns best match's value for target_field.
        """
        try:
            self._ensure_store_loaded()
            if not self._invoice_records:
                return None

            # Build query from known fields
            query_text = self._fields_to_text(known_fields)

            # Embed query
            embedder = self._get_embedder()
            if embedder is None:
                return self._keyword_rag_lookup(known_fields, target_field)

            import numpy as np
            query_vec = embedder.encode([query_text])[0]

            # Search index
            if self._index is not None:
                distances, indices = self._index.search(
                    np.array([query_vec], dtype="float32"), k=5
                )
                best_matches = [self._invoice_records[i] for i in indices[0] if i < len(self._invoice_records)]
            else:
                best_matches = self._invoice_records[:5]

            # Extract target field from best matches
            values = []
            for match in best_matches:
                v = match.get("fields", {}).get(target_field)
                if v is not None:
                    values.append(v)

            if not values:
                return None

            # Majority vote for string fields, average for numeric
            if all(isinstance(v, (int, float)) for v in values if v is not None):
                numeric_vals = [float(v) for v in values]
                avg_val = round(sum(numeric_vals) / len(numeric_vals), 2)
                return {"value": avg_val, "confidence": 0.65}
            else:
                from collections import Counter
                most_common = Counter(str(v) for v in values).most_common(1)
                return {"value": most_common[0][0], "confidence": 0.6}

        except Exception as e:
            logger.warning(f"RAG lookup failed: {e}")
            return None

    def _keyword_rag_lookup(self, known_fields: dict, target_field: str) -> Optional[dict]:
        """Fallback keyword-based lookup when embeddings not available."""
        vendor = known_fields.get("vendor_name", "")
        if not vendor or not self._invoice_records:
            return None

        matches = [
            r for r in self._invoice_records
            if vendor.lower() in str(r.get("fields", {}).get("vendor_name", "")).lower()
        ]

        for match in matches[:3]:
            v = match.get("fields", {}).get(target_field)
            if v is not None:
                return {"value": v, "confidence": 0.55}
        return None

    def _llm_context_reasoning(self, known_fields: dict, target_field: str, damage_severity: str) -> Optional[dict]:
        """
        Ask LLM to infer missing field purely from context of known fields.
        This is a low-confidence last resort.
        """
        api_key = os.getenv("OPENAI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            return self._rule_based_inference(known_fields, target_field)

        known_summary = json.dumps(
            {k: v for k, v in known_fields.items() if v is not None}, indent=2
        )
        prompt = f"""You are an invoice reconstruction assistant.
Given these known invoice fields:
{known_summary}

The field "{target_field}" is missing (likely due to document damage: severity={damage_severity}).
Based on the context above, what is the most likely value for "{target_field}"?

Respond with JSON only: {{"value": <your inference or null>, "confidence": <0.0-1.0>, "reasoning": "<brief>"}}
If you cannot make a reasonable inference, return {{"value": null, "confidence": 0.0, "reasoning": "insufficient context"}}
"""

        try:
            if os.getenv("OPENAI_API_KEY"):
                from openai import OpenAI
                client = OpenAI()
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=200,
                    temperature=0.1,
                    response_format={"type": "json_object"},
                )
                raw = response.choices[0].message.content
            else:
                from google import genai
                client = genai.Client(api_key=api_key)
                response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt
                )
                raw = response.text

            import re
            raw = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`")
            result = json.loads(raw)
            if result.get("value") is not None and result.get("confidence", 0) > 0.3:
                return {"value": result["value"], "confidence": min(result["confidence"], 0.65)}

        except Exception as e:
            logger.warning(f"LLM context reasoning failed: {e}")

        return self._rule_based_inference(known_fields, target_field)

    def _rule_based_inference(self, known_fields: dict, target_field: str) -> Optional[dict]:
        """Hard-coded business rules for common fields."""
        rules = {
            "currency": lambda f: "INR" if f.get("vendor_gstin") else ("USD" if "USD" in str(f) else None),
            "tax_rate_percent": lambda f: 18.0 if f.get("vendor_gstin") else None,  # GST default in India
            "payment_terms": lambda f: "Net 30",
            "payment_method": lambda f: "Bank Transfer",
        }
        if target_field in rules:
            value = rules[target_field](known_fields)
            if value is not None:
                return {"value": value, "confidence": 0.45}
        return None

    def add_invoice_to_store(self, invoice_fields: dict, invoice_id: str):
        """Add a completed invoice to the vector store for future RAG lookups."""
        record = {"id": invoice_id, "fields": invoice_fields}
        self._invoice_records.append(record)

        # Persist to disk
        store_file = self.vector_store_path / "invoices.json"
        self.vector_store_path.mkdir(parents=True, exist_ok=True)
        all_records = self._load_records()
        all_records[invoice_id] = record
        with open(store_file, "w") as f:
            json.dump(all_records, f, indent=2)

        # Re-index
        self._rebuild_index()
        logger.info(f"  Added invoice {invoice_id} to RAG store ({len(self._invoice_records)} total)")

    def _ensure_store_loaded(self):
        if self._store_loaded:
            return
        records_dict = self._load_records()
        self._invoice_records = list(records_dict.values())
        self._rebuild_index()
        self._store_loaded = True

    def _load_records(self) -> dict:
        store_file = self.vector_store_path / "invoices.json"
        if store_file.exists():
            with open(store_file) as f:
                return json.load(f)
        return {}

    def _rebuild_index(self):
        if not self._invoice_records:
            return
        try:
            import faiss
            import numpy as np
            embedder = self._get_embedder()
            if embedder is None:
                return
            texts = [self._fields_to_text(r.get("fields", {})) for r in self._invoice_records]
            vecs = embedder.encode(texts).astype("float32")
            dim = vecs.shape[1]
            self._index = faiss.IndexFlatL2(dim)
            self._index.add(vecs)
        except Exception as e:
            logger.warning(f"FAISS index build failed (non-critical): {e}")

    def _get_embedder(self):
        if self._embedder is not None:
            return self._embedder
        try:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer("all-MiniLM-L6-v2")
            return self._embedder
        except ImportError:
            return None

    def _fields_to_text(self, fields: dict) -> str:
        parts = []
        for k, v in fields.items():
            if v is not None:
                parts.append(f"{k}: {v}")
        return " | ".join(parts)
