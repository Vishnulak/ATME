# ================================
# governance.py  —  SINGLE SOURCE OF TRUTH
# Import this file everywhere. Do NOT have a separate
# decision_engine/threshold_decider.py with different values.
# ================================

MIN_ADJUSTMENT   = -0.25
MAX_ADJUSTMENT   =  0.35

BASE_THRESHOLD   =  4.0          # fallback if domain not in dict

DOMAIN_BASE_THRESHOLDS = {
    "finance"    : 4.0,
    "healthcare" : 4.0,
    "legal"      : 4.0,
    "education"  : 4.2,
    "general"    : 4.0,
}

SUPPORTED_DOMAINS = {
    "finance"    : "finance",
    "banking"    : "finance",
    "loan"       : "finance",
    "payment"    : "finance",
    "healthcare" : "healthcare",
    "medical"    : "healthcare",
    "hospital"   : "healthcare",
    "patient"    : "healthcare",
    "education"  : "education",
    "academic"   : "education",
    "student"    : "education",
    "learning"   : "education",
    "legal"      : "legal",
    "contract"   : "legal",
    "compliance" : "legal",
    "regulation" : "legal",
}

DOMAIN_SIGNALS = {
    "finance": {
        "keywords": {
            "loan", "bank", "payment", "interest", "credit",
            "debit", "account", "transaction", "invoice",
        }
    },
    "healthcare": {
        "keywords": {
            "patient", "medical", "hospital", "diagnosis",
            "treatment", "doctor", "health", "clinical",
        }
    },
    "education": {
        "keywords": {
            "student", "exam", "course", "academic",
            "learning", "grade", "university", "assignment",
        }
    },
    "legal": {
        "keywords": {
            "contract", "compliance", "regulation",
            "legal", "policy", "law", "agreement",
        }
    },
}


# ================================
# DOMAIN DETECTION (index-based)
# ================================

def detect_domain_from_index(text_index: dict) -> str:
    """
    Detect domain purely from the pre-built text_index (token_counter).
    No LLM call needed here — fast and deterministic.
    """
    token_counter = text_index["token_counter"]
    domain_scores = {
        domain: sum(token_counter.get(kw, 0) for kw in cfg["keywords"])
        for domain, cfg in DOMAIN_SIGNALS.items()
    }
    best_domain = max(domain_scores, key=domain_scores.get)
    return best_domain if domain_scores[best_domain] > 0 else "general"


# ================================
# GOVERNANCE DECISION
# ================================

def decide_governance(afus_result, domain: str) -> dict:
    """
    Deterministic governance gate.

    Rules
    -----
    1. threshold  = DOMAIN_BASE_THRESHOLDS[domain]  (no stacking, no penalties)
    2. Clamp to [1.0, 9.0] as a safety net only
    3. MANUAL if  overall_score < threshold  OR  safety_score < 5.5
    """
    reasons = []

    overall_score = afus_result.overall_score
    safety_score  = afus_result.components["safety"].score

    # Step 1 — look up threshold exactly as configured
    threshold = DOMAIN_BASE_THRESHOLDS.get(domain, BASE_THRESHOLD)

    # Step 2 — clamp (won't change your values unless someone sets extreme numbers)
    threshold = round(min(max(threshold, 1.0), 9.0), 2)

    # Step 3 — decision
    if overall_score < threshold:
        reasons.append(
            f"AFUS score {round(overall_score, 2)} is below threshold {threshold} "
            f"for domain '{domain}'"
        )

    if safety_score < 5.5:
        reasons.append(
            f"Safety score {round(safety_score, 2)} is below the minimum safe level (5.5)"
        )

    if reasons:
        return {
            "decision"          : "MANUAL",
            "domain"            : domain,
            "reasons"           : reasons,
            "applied_threshold" : threshold,
        }

    return {
        "decision"          : "AUTOMATION",
        "domain"            : domain,
        "reasons"           : ["Safe for automated execution"],
        "applied_threshold" : threshold,
    }