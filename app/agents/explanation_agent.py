"""Explanation Agent generating explainable insights via LLM with deterministic fallback."""

import json
import logging
from typing import Any, Dict, List, Optional
import httpx
from pydantic import BaseModel, Field

from app.config import settings

logger = logging.getLogger(__name__)


class ExplanationOutput(BaseModel):
    """Structured explainability output schema."""
    summary: str = Field(..., description="High-level natural language summary of analysis")
    reasons: List[str] = Field(default_factory=list, description="Numbered bulleted rationale")


class ExplanationAgent:
    """Explains quantitative ML model outputs without fabricating market figures."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None
    ):
        self.api_key = api_key or settings.OPENAI_API_KEY
        self.base_url = (base_url or settings.OPENAI_BASE_URL).rstrip("/")
        self.model_name = model_name or settings.OPENAI_MODEL

    def explain(self, context_payload: Dict[str, Any]) -> ExplanationOutput:
        """Generate structured natural language explanation from numerical model results."""
        if settings.USE_MOCK_DATA or not self.api_key:
            return self._generate_deterministic_explanation(context_payload)

        try:
            return self._call_llm_explanation(context_payload)
        except Exception as e:
            logger.warning("LLM explanation call failed: %s. Using deterministic fallback.", str(e))
            return self._generate_deterministic_explanation(context_payload)

    def _call_llm_explanation(self, payload: Dict[str, Any]) -> ExplanationOutput:
        """Invoke OpenAI-compatible chat completion endpoint."""
        prompt = (
            "You are the NeuroTrust AI reasoning engine. You MUST strictly explain the provided structured quantitative trading signals.\n"
            "DO NOT invent prices, dates, unstated technical indicators, or random probabilities.\n"
            "Return valid JSON ONLY matching schema: {\"summary\": \"...\", \"reasons\": [\"...\", \"...\"]}\n\n"
            f"STRUCTURED INPUT:\n{json.dumps(payload, indent=2)}"
        )

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        body = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": "You are a quantitative finance explanation engine. You output strict JSON only."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.2,
            "response_format": {"type": "json_object"}
        }

        endpoint = f"{self.base_url}/chat/completions"
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(endpoint, headers=headers, json=body)
            resp.raise_for_status()
            data = resp.json()
            raw_text = data["choices"][0]["message"]["content"]
            parsed = json.loads(raw_text)
            return ExplanationOutput(
                summary=parsed.get("summary", "Analysis completed based on quantitative signals."),
                reasons=parsed.get("reasons", [])
            )

    def _generate_deterministic_explanation(self, p: Dict[str, Any]) -> ExplanationOutput:
        """Rule-based deterministic explanation synthesis."""
        sym = p.get("symbol", "the asset")
        regime = p.get("regime", {}).get("label", "NEUTRAL")
        reg_conf = p.get("regime", {}).get("confidence", 0.8)
        direction = p.get("direction", {}).get("prediction", "NEUTRAL")
        dir_conf = p.get("direction", {}).get("confidence", 0.5)
        probs = p.get("direction", {}).get("probabilities", {})
        exp_vol = p.get("volatility", {}).get("expected", 0.25)
        imp_vol = p.get("options", {}).get("implied_volatility", 0.25)
        edge = p.get("options", {}).get("volatility_edge", 0.0)
        action = p.get("decision", {}).get("action", "HOLD")
        risk = p.get("decision", {}).get("risk", "MEDIUM")

        summary = (
            f"{sym} exhibits a {regime} regime with {action} signal recommendation. "
            f"Directional probability favors {direction} ({dir_conf*100:.1f}%) under {risk.lower()} risk conditions."
        )

        reasons = []
        reasons.append(f"Market structure classified as {regime} (confidence: {reg_conf*100:.1f}%).")
        reasons.append(
            f"Directional probability distribution: Up {probs.get('up', 0.0)*100:.1f}%, "
            f"Down {probs.get('down', 0.0)*100:.1f}%, Neutral {probs.get('neutral', 0.0)*100:.1f}%."
        )
        
        if abs(edge) >= 0.01:
            edge_type = "premium" if edge > 0 else "discount"
            reasons.append(
                f"Options volatility edge is {edge*100:+.1f}% (Expected: {exp_vol*100:.1f}% vs Implied: {imp_vol*100:.1f}%), "
                f"indicating implied volatility is trading at a relative {edge_type}."
            )
        else:
            reasons.append(f"Options implied volatility ({imp_vol*100:.1f}%) aligns closely with expected volatility ({exp_vol*100:.1f}%).")

        reasons.append(f"Action '{action}' selected based on multi-model alignment with overall risk assessed as {risk}.")

        return ExplanationOutput(summary=summary, reasons=reasons)
