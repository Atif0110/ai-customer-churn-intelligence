"""Optional commentary that keeps the demo model's limitations explicit."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

from backend.core.exceptions import LLMServiceError

logger = logging.getLogger(__name__)


def _build_prompt(ds: Dict[str, Any]) -> str:
    score = float(ds.get("churn_probability", 0))
    band = ds.get("risk_level", "Unknown")
    drivers = "\n".join(f"- {driver}" for driver in ds.get("drivers", []))
    return f"""Write explanatory text for a churn scoring demo.

Demo score: {score:.1%}. This is not a calibrated churn probability.
Demo band: {band}
Rule signals:
{drivers}

Use these headings only:
**Signals shown by the demo rules**
**Questions a team could investigate**
**Limitations**

Explain only listed rule signals. Offer two exploratory questions. State that the score is
based on 18 hand-authored toy profiles and is not validated or calibrated. Do not claim
actual churn likelihood, urgency, revenue impact, confidence, or causal effect.
"""


def _fallback_explanation(ds: Dict[str, Any]) -> str:
    drivers = ds.get("drivers", [])
    signal_text = "\n".join(f"- {driver}" for driver in drivers) or "- No demo rule signal was returned."
    return (
        "**Signals shown by the demo rules**\n"
        f"{signal_text}\n\n"
        "**Questions a team could investigate**\n"
        "- Check whether usage and support data are complete and representative.\n"
        "- Compare these signals with observed renewal outcomes before taking action.\n\n"
        "**Limitations**\n"
        "This score comes from 18 hand-authored toy profiles and is not validated or calibrated. "
        "It does not establish churn likelihood or the effect of an intervention.\n\n"
        "*Rule-based demo commentary.*"
    )


class GenAIService:
    def __init__(self, max_retries: int = 2) -> None:
        self.max_retries = max(1, max_retries)
        self._llm: Optional[Any] = None
        try:
            from backend.llm.factory import get_llm

            self._llm = get_llm()
        except Exception as exc:
            logger.info("Optional commentary provider unavailable: %s", exc)

    def generate_explanation(self, ds_output: Dict[str, Any]) -> str:
        if self._llm is None:
            return _fallback_explanation(ds_output)
        prompt = _build_prompt(ds_output)
        for attempt in range(self.max_retries):
            try:
                result = self._llm.generate(prompt)
                if result and len(result.strip()) > 30:
                    return result.strip()
            except Exception as exc:
                logger.warning("Commentary request failed: %s", exc)
            if attempt + 1 < self.max_retries:
                time.sleep(2**attempt)
        logger.warning("Commentary provider retries exhausted; returning local explanation")
        return _fallback_explanation(ds_output)


_service = GenAIService()


def generate_explanation(ds_output: Dict[str, Any]) -> str:
    return _service.generate_explanation(ds_output)
