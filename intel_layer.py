"""
intel_layer.py — Phase 2: Project Intelligence Extraction
Rate-limit safe: parallel calls with backoff, token budget per call kept small.
"""

import os
import json
import time
import logging
import concurrent.futures
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger("intel_layer")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
groq_client  = Groq(api_key=GROQ_API_KEY)

MODEL          = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
MAX_TOKENS     = int(os.getenv("GROQ_MAX_TOKENS", "768"))   # balanced: enough for outputs, safe for TPM
TEMPERATURE    = float(os.getenv("GROQ_TEMPERATURE", "0.1"))
THREAD_WORKERS = int(os.getenv("THREAD_WORKERS", "2"))       # ← reduced from 4 to 2 parallel calls


# ─────────────────────────────────────────────────────────────────────────────
# Prompt templates — kept concise to minimise token usage
# ─────────────────────────────────────────────────────────────────────────────
EXTRACTION_PROMPTS: dict[str, str] = {
    "core": """
You are a senior AI systems architect. Analyse the project report below.
Return ONLY valid JSON — no markdown, no explanation.

{
  "intent": "<one-sentence purpose>",
  "domain": "<legal | healthcare | finance | education | government | logistics | other>",
  "complexity": "<low | medium | high | very_high>",
  "reasoning_intensity": "<low | medium | high | very_high>"
}

PROJECT REPORT:
<<REPORT>>
""",

    "io": """
You are a senior AI systems architect. Analyse the project report below.

TASK: Extract what goes INTO this system and what comes OUT of it.

inputs  = data, documents, or requests the system receives (e.g. "Loan application form", "Applicant income data")
outputs = results, decisions, or reports the system produces (e.g. "Loan approval decision", "Eligibility score")

You MUST always populate both arrays. Never return empty arrays.
Return ONLY valid JSON — no markdown, no explanation.

{
  "inputs": ["<concrete input 1>", "<concrete input 2>"],
  "outputs": ["<concrete output 1>", "<concrete output 2>"]
}

PROJECT REPORT:
<<REPORT>>
""",

    "risk_compliance": """
You are a senior AI systems architect. Analyse the project report below.

TASK: Identify risks, compliance requirements, and constraints.

risks       = things that could go wrong (e.g. "Data breach", "System downtime", "Human error in rule updates")
compliance  = regulations or standards that apply (e.g. "GDPR", "Financial Data Protection", "SOX")
constraints = limitations on the system (e.g. "Legacy tech stack", "Static rules cannot adapt dynamically")

You MUST always populate all three arrays. Never return empty arrays.
Return ONLY valid JSON — no markdown, no explanation.

{
  "risks": ["<risk 1>", "<risk 2>"],
  "compliance": ["<compliance requirement 1>", "<compliance requirement 2>"],
  "constraints": ["<constraint 1>", "<constraint 2>"]
}

PROJECT REPORT:
<<REPORT>>
""",

    "capabilities": """
You are a senior AI systems architect. Analyse the project report below.

TASK: Identify what the system needs to work.

required_capabilities = functional abilities the system must have (e.g. "Rule-based scoring", "PDF parsing", "User authentication")
required_tools        = specific technologies, platforms, or software needed (e.g. "MySQL", "Apache Tomcat", "REST API")

You MUST always populate both arrays with at least 2 items each. Never return empty arrays.
Return ONLY valid JSON — no markdown, no explanation.

{
  "required_capabilities": ["<capability 1>", "<capability 2>"],
  "required_tools": ["<tool 1>", "<tool 2>"]
}

PROJECT REPORT:
<<REPORT>>
""",
}


# ─────────────────────────────────────────────────────────────────────────────
# Report builder
# ─────────────────────────────────────────────────────────────────────────────
def build_report_text(afus_json: dict) -> str:
    """
    Build a concise report from AFUS JSON.
    Truncated to ~1500 chars to keep token usage low across 4 parallel calls.
    """
    doc   = afus_json.get("document", {})
    gov   = afus_json.get("governance", {})
    comps = afus_json.get("components", {})

    raw_text = doc.get("extracted_text", "")[:1000]  # truncate source text

    lines = [
        "=== PROJECT TEXT ===",
        raw_text,
        "",
        "=== GOVERNANCE ===",
        f"Decision: {gov.get('decision', 'N/A')}",
        f"Domain  : {gov.get('domain', 'N/A')}",
        f"Score   : {afus_json.get('afus_score', 'N/A')}",
        f"Strengths : {', '.join(afus_json.get('strengths', []))}",
        f"Weaknesses: {', '.join(afus_json.get('weaknesses', []))}",
        "",
        "=== COMPONENTS ===",
    ]

    for comp_name, comp_data in comps.items():
        lines.append(f"[{comp_name.upper()}] score={comp_data.get('score', 'N/A')}")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Single Groq call with exponential backoff
# ─────────────────────────────────────────────────────────────────────────────
def call_groq_sync(dimension: str, prompt_template: str, report_text: str,
                   max_retries: int = 5) -> tuple[str, dict]:
    prompt = prompt_template.replace("<<REPORT>>", report_text)
    delay  = 5

    for attempt in range(max_retries):
        try:
            t0       = time.perf_counter()
            response = groq_client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=MAX_TOKENS,
                temperature=TEMPERATURE,
            )
            elapsed = round(time.perf_counter() - t0, 3)
            raw     = response.choices[0].message.content.strip()
            logger.info("Groq [%s] OK in %.3fs | tokens=%s",
                        dimension, elapsed,
                        response.usage.total_tokens if response.usage else "?")

            if raw.startswith("```"):
                raw = "\n".join(
                    line for line in raw.splitlines()
                    if not line.strip().startswith("```")
                ).strip()

            try:
                return dimension, json.loads(raw)
            except json.JSONDecodeError as exc:
                logger.warning("JSON parse error [%s]: %s", dimension, exc)
                return dimension, {"_parse_error": str(exc), "_raw": raw}

        except Exception as e:
            err_str = str(e)
            if ("429" in err_str or "rate_limit" in err_str.lower()) and attempt < max_retries - 1:
                logger.warning("Rate limit [%s] — waiting %ds (attempt %d/%d)",
                               dimension, delay, attempt + 1, max_retries)
                time.sleep(delay)
                delay = min(delay * 2, 60)
                continue
            logger.error("Groq call failed [%s]: %s", dimension, e)
            return dimension, {"_error": str(e)}

    return dimension, {"_error": "max retries exceeded"}


# ─────────────────────────────────────────────────────────────────────────────
# Parallel extraction with controlled concurrency
# ─────────────────────────────────────────────────────────────────────────────
def parallel_extract(report_text: str) -> dict[str, Any]:
    """
    Fan-out extraction with THREAD_WORKERS=2 to stay within TPM limits.
    The 4 dimensions run in 2 batches of 2 concurrent calls.
    """
    results: dict[str, Any] = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=THREAD_WORKERS) as pool:
        futures = {
            pool.submit(call_groq_sync, dim, tmpl, report_text): dim
            for dim, tmpl in EXTRACTION_PROMPTS.items()
        }
        for future in concurrent.futures.as_completed(futures):
            dim = futures[future]
            try:
                _, data = future.result()
                results[dim] = data
            except Exception as exc:
                logger.error("Dimension '%s' failed: %s", dim, exc)
                results[dim] = {"_error": str(exc)}

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Merge results
# ─────────────────────────────────────────────────────────────────────────────
def merge_intelligence(raw_parts: dict[str, Any]) -> dict[str, Any]:
    core      = raw_parts.get("core", {})
    io        = raw_parts.get("io", {})
    risk_comp = raw_parts.get("risk_compliance", {})
    caps      = raw_parts.get("capabilities", {})

    return {
        "intent"               : core.get("intent", ""),
        "domain"               : core.get("domain", ""),
        "complexity"           : core.get("complexity", ""),
        "reasoning_intensity"  : core.get("reasoning_intensity", ""),
        "inputs"               : io.get("inputs", []),
        "outputs"              : io.get("outputs", []),
        "constraints"          : risk_comp.get("constraints", []),
        "risks"                : risk_comp.get("risks", []),
        "compliance"           : risk_comp.get("compliance", []),
        "required_capabilities": caps.get("required_capabilities", []),
        "required_tools"       : caps.get("required_tools", []),
    }