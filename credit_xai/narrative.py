"""XAI + GenAI : transformer une explication SHAP en texte compréhensible.

Deux modes :
- `template_narrative` : déterministe, sans dépendance externe (utilisé par défaut,
  en CI et lorsqu'aucune clé API n'est disponible) ;
- `llm_narrative` : reformulation par Claude (Anthropic API), contrainte à ne
  s'appuyer QUE sur les facteurs SHAP fournis (pas d'invention de causes).
"""

from __future__ import annotations

import json
import os

FEATURE_LABELS_FR = {
    "checking_status": "le solde du compte courant",
    "duration": "la durée du crédit (mois)",
    "credit_history": "l'historique de crédit",
    "purpose": "l'objet du crédit",
    "credit_amount": "le montant demandé",
    "savings_status": "l'épargne disponible",
    "employment": "l'ancienneté dans l'emploi",
    "installment_commitment": "le taux d'effort (mensualité / revenu)",
    "other_parties": "la présence d'un garant / co-emprunteur",
    "residence_since": "l'ancienneté au domicile",
    "property_magnitude": "le patrimoine",
    "age": "l'âge",
    "other_payment_plans": "les autres crédits en cours",
    "housing": "le statut de logement",
    "existing_credits": "le nombre de crédits dans la banque",
    "job": "la catégorie d'emploi",
    "num_dependents": "le nombre de personnes à charge",
    "own_telephone": "le téléphone enregistré",
}

LLM_MODEL = os.getenv("NARRATIVE_MODEL", "claude-opus-5-5")


def template_narrative(explanation: dict) -> str:
    p = explanation["default_probability"]
    decision = explanation["decision"]
    lines = [
        f"Probabilité de défaut estimée : {p:.1%} (seuil {explanation['threshold']:.0%}) "
        f"→ décision recommandée : {decision}.",
        "Principaux facteurs :",
    ]
    for f in explanation["top_factors"]:
        label = FEATURE_LABELS_FR.get(f["feature"], f["feature"])
        sens = "augmente" if f["shap_value"] > 0 else "réduit"
        lines.append(f"- {label} = {f['value']} {sens} le risque (SHAP {f['shap_value']:+.3f}).")
    return "\n".join(lines)


SYSTEM_PROMPT = (
    "Tu es un analyste crédit. On te fournit la sortie d'un modèle de scoring et les "
    "principales contributions SHAP (en log-odds ; positif = augmente le risque de défaut). "
    "Rédige en français, en 4 phrases maximum, une explication claire et neutre destinée au "
    "client. N'utilise QUE les facteurs fournis, n'invente aucune cause, ne mentionne pas de "
    "caractéristique protégée, et suggère au plus une action concrète pour améliorer le dossier."
)


def llm_narrative(explanation: dict) -> str:
    """Reformule l'explication avec Claude. Lève une exception si l'appel échoue."""
    import anthropic

    client = anthropic.Anthropic()
    payload = {k: explanation[k] for k in ("default_probability", "decision", "threshold", "top_factors")}
    response = client.beta.messages.create(
        model=LLM_MODEL,
        max_tokens=2000,
        system=SYSTEM_PROMPT,
        output_config={"effort": "low"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("Le modèle a refusé la requête")
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    if not text:
        raise RuntimeError("Réponse vide du modèle")
    return text


def narrate(explanation: dict, use_llm: bool = True) -> tuple[str, str]:
    """Renvoie (texte, source). Repli automatique sur le gabarit en cas d'échec."""
    if use_llm and (os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")):
        try:
            return llm_narrative(explanation), "llm"
        except Exception:  # noqa: BLE001 - toute erreur => repli déterministe
            pass
    return template_narrative(explanation), "template"
