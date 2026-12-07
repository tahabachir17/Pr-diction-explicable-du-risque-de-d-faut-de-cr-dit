"""XAI + GenAI : transformer une explication SHAP en texte clair pour un conseiller bancaire.

Le LLM ne « décide » rien : il reformule uniquement les faits calculés par le modèle et
SHAP (probabilité, seuil, top facteurs). Sans identifiants Anthropic (ou en cas d'erreur),
on retombe sur une explication déterministe générée par template, ce qui garde l'API, les
tests et la CI totalement indépendants d'un service externe.

Activation : définir ANTHROPIC_API_KEY (ou se connecter avec `ant auth login`).
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from credit_xai.explain import template_narrative

logger = logging.getLogger(__name__)

MODEL = os.getenv("GENAI_MODEL", "claude-opus-5-5")

SYSTEM_PROMPT = (
    "Tu es un assistant qui explique des décisions de scoring crédit à un conseiller bancaire. "
    "Tu reçois la sortie d'un modèle XGBoost et ses valeurs SHAP (en log-odds : une valeur "
    "positive augmente le risque de défaut, une valeur négative le réduit). "
    "Rédige en français 4 à 6 phrases sobres : la décision et la probabilité, puis le rôle de "
    "chacun des facteurs principaux, puis une piste concrète que le client pourrait améliorer. "
    "N'invente aucun chiffre ni aucun facteur absent des données. Ne mentionne jamais de "
    "caractéristique protégée (sexe, situation familiale, nationalité) comme piste d'amélioration ; "
    "si l'une d'elles figure parmi les facteurs, signale-la comme point d'attention éthique."
)


def _facts(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "probabilite_defaut": round(result["probability_default"], 4),
        "seuil_decision": result["threshold"],
        "decision": "risque élevé" if result["prediction"] == 1 else "risque acceptable",
        "probabilite_moyenne_portefeuille": round(result["base_probability"], 4),
        "facteurs_principaux": [
            {
                "variable": f["label"],
                "valeur": f["value"],
                "contribution_shap": f["shap_value"],
                "effet": "augmente le risque" if f["direction"] == "increases_risk" else "réduit le risque",
            }
            for f in result["top_factors"]
        ],
    }


def llm_available() -> bool:
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN") or os.getenv("GENAI_ENABLED"))


def generate_narrative(result: dict[str, Any]) -> dict[str, str]:
    """Retourne {"text": ..., "source": "llm" | "template"}."""
    if not llm_available():
        return {"text": template_narrative(result), "source": "template"}
    try:
        import anthropic

        client = anthropic.Anthropic()
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=1024,
            output_config={"effort": "low"},
            # Si le modèle décline la requête, l'API la rejoue sur un modèle de repli.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": "Explique cette décision :\n" + json.dumps(_facts(result), ensure_ascii=False, indent=2),
                }
            ],
        )
        if response.stop_reason == "refusal":
            raise RuntimeError("requête déclinée par le modèle")
        text = "".join(block.text for block in response.content if block.type == "text").strip()
        if not text:
            raise RuntimeError("réponse vide")
        return {"text": text, "source": "llm"}
    except Exception as exc:  # noqa: BLE001 - toute erreur LLM => repli déterministe
        logger.warning("GenAI indisponible (%s) : repli sur le template.", exc)
        return {"text": template_narrative(result), "source": "template"}
