"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         PHASE 5 — AGENTIC FRAMEWORK SELECTION (Flask + Groq)               ║
║  Input : Phase 3 & 4 JSON (agent_mapping + workflow)                        ║
║  Output: Recommended agentic framework with detailed reasoning              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os
import json
from flask import Flask, request, jsonify
from groq import Groq
from dotenv import load_dotenv
load_dotenv()

# ─────────────────────────────────────────────────────────────────────────────
# APP SETUP
# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__)

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise EnvironmentError(
        "\n\n  ❌  GROQ_API_KEY environment variable is not set.\n"
        "  Set it before starting the server:\n\n"
        "      Windows  : set GROQ_API_KEY=gsk_...\n"
        "      Mac/Linux: export GROQ_API_KEY=gsk_...\n"
        "      .env file: GROQ_API_KEY=gsk_...\n"
    )

client = Groq(api_key=GROQ_API_KEY)

MODEL = "llama-3.3-70b-versatile"   # Best Groq model for structured reasoning


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: EXTRACT SIGNALS FROM JSON
# ─────────────────────────────────────────────────────────────────────────────
def extract_signals(payload: dict) -> dict:
    """
    Derives decision signals from the Phase 3 & 4 JSON.

    Signals fed into the LLM reasoning prompt:
      - agent_count          : number of distinct agents
      - has_feedback_loop    : any step has feedback_loop=True
      - tool_usage           : any agent uses external tools
      - memory_required      : any agent needs persistent memory
      - avg_confidence       : average confidence threshold across steps
      - escalation_present   : any step has a non-null escalation path
      - autonomy_levels      : unique autonomy levels found
      - reasoning_depths     : unique reasoning depths found
      - step_count           : total workflow steps
      - domain               : problem domain string
    """
    agents      = payload.get("phase3_agent_mapping", {}).get("agent_mapping", [])
    steps       = payload.get("phase4", {}).get("workflow_json", {}).get("workflow_steps", [])
    domain      = payload.get("phase4", {}).get("workflow_json", {}).get("domain", "unknown")

    agent_count          = len(agents)
    has_feedback_loop    = any(s.get("feedback_loop", False) for s in steps)
    tool_usage           = any(a.get("tool_access_needed", False) for a in agents)
    memory_required      = any(a.get("memory_required", False) for a in agents)
    escalation_present   = any(s.get("escalation_path") for s in steps)
    autonomy_levels      = list({a.get("autonomy_level", "Unknown") for a in agents})
    reasoning_depths     = list({a.get("reasoning_depth", "Unknown") for a in agents})
    step_count           = len(steps)

    confidence_values = [
        s["decision_branch"]["confidence_threshold"]
        for s in steps
        if "decision_branch" in s and "confidence_threshold" in s["decision_branch"]
    ]
    avg_confidence = round(sum(confidence_values) / len(confidence_values), 3) if confidence_values else 0.0

    return {
        "agent_count"        : agent_count,
        "has_feedback_loop"  : has_feedback_loop,
        "tool_usage"         : tool_usage,
        "memory_required"    : memory_required,
        "avg_confidence"     : avg_confidence,
        "escalation_present" : escalation_present,
        "autonomy_levels"    : autonomy_levels,
        "reasoning_depths"   : reasoning_depths,
        "step_count"         : step_count,
        "domain"             : domain,
    }


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: BUILD SYSTEM PROMPT
# ─────────────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """
You are an expert AI architect specialising in agentic system design.

Your job is Phase 5 — Agentic Framework Selection.

Given a structured JSON of signals extracted from an agent workflow, you must:
1. Analyse the signals.
2. Compute or reason about an AFUS (Agentic Framework Uncertainty Score).
3. Decide on the BEST agentic framework from this list:
   - ReAct (Reasoning + Acting)
   - Chain-of-Thought (CoT)
   - Multi-agent Orchestration
   - Crew-based Collaboration
   - Tool-augmented Agent
   - Hybrid (any combination — specify which)

4. Return a JSON object with EXACTLY these keys (no extra text):
{
  "afus_score": <float 0-1, higher = more uncertainty/complexity>,
  "afus_breakdown": {
    "uncertainty": <float 0-1>,
    "tool_dependency": <float 0-1>,
    "collaboration_need": <float 0-1>,
    "memory_complexity": <float 0-1>,
    "dynamic_environment": <float 0-1>
  },
  "recommended_framework": "<framework name>",
  "reasoning_pattern": "<e.g. ReAct reasoning + Chain-of-Thought sub-steps>",
  "reason": "<2-3 sentence explanation>",
  "key_factors": ["<factor1>", "<factor2>", "<factor3>"],
  "alternative_framework": "<second-best option>",
  "implementation_notes": "<1-2 sentence practical hint>"
}

Be precise, structured, and grounded in the provided signals.
""".strip()


def build_user_prompt(signals: dict, raw_payload: dict) -> str:
    workflow_explanation = (
        raw_payload.get("phase4", {}).get("workflow_explanation", "Not provided.")
    )
    return f"""
## Extracted Signals (Phase 3 & 4 Output)

```json
{json.dumps(signals, indent=2)}
```

## Workflow Narrative
{workflow_explanation}

Based on these signals and the narrative, perform Phase 5 — Agentic Framework Selection.
Return ONLY the JSON object as specified. No preamble, no markdown fences.
""".strip()


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: CALL GROQ
# ─────────────────────────────────────────────────────────────────────────────
def call_groq(system_prompt: str, user_prompt: str) -> dict:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=1024,
    )
    raw_text = response.choices[0].message.content.strip()

    # Safely parse JSON — strip any accidental markdown fences
    if raw_text.startswith("```"):
        lines = raw_text.splitlines()
        raw_text = "\n".join(
            line for line in lines if not line.strip().startswith("```")
        )

    return json.loads(raw_text)


# ─────────────────────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def index():
    """Health-check / usage guide."""
    return jsonify({
        "service"     : "Phase 5 — Agentic Framework Selection",
        "version"     : "1.0.0",
        "status"      : "running",
        "usage"       : {
            "endpoint" : "POST /select-framework",
            "body"     : "Phase 3 & 4 JSON payload",
            "response" : "Recommended agentic framework + AFUS score + reasoning",
        },
        "healthcheck" : "GET /health",
    })


@app.route("/health", methods=["GET"])
def health():
    masked_key = f"{GROQ_API_KEY[:6]}{'*' * 20}" if GROQ_API_KEY else "NOT SET"
    return jsonify({
        "status"   : "ok",
        "model"    : MODEL,
        "groq_key" : masked_key,
    })


@app.route("/select-framework", methods=["POST"])
def select_framework():
    """
    Main endpoint.

    POST body : Phase 3 & 4 JSON (as shown in the example payload).
    Returns   : Full Phase 5 framework selection output.
    """
    # ── 1. Parse input ────────────────────────────────────────────────────────
    payload = request.get_json(silent=True)
    if not payload:
        return jsonify({"error": "Invalid JSON body. Send the Phase 3 & 4 JSON."}), 400

    # ── 2. Extract signals ────────────────────────────────────────────────────
    try:
        signals = extract_signals(payload)
    except Exception as e:
        return jsonify({"error": f"Signal extraction failed: {str(e)}"}), 422

    # ── 3. Build prompts & call Groq ──────────────────────────────────────────
    system_prompt = SYSTEM_PROMPT
    user_prompt   = build_user_prompt(signals, payload)

    try:
        llm_output = call_groq(system_prompt, user_prompt)
    except json.JSONDecodeError as e:
        return jsonify({"error": f"LLM returned non-JSON output: {str(e)}"}), 502
    except Exception as e:
        return jsonify({"error": f"Groq API error: {str(e)}"}), 502

    # ── 4. Compose final response ─────────────────────────────────────────────
    result = {
        "pipeline"   : "Phase 5 — Agentic Framework Selection",
        "domain"     : signals["domain"],
        "signals"    : signals,
        "output"     : {
            "afus_score"           : llm_output.get("afus_score"),
            "afus_breakdown"       : llm_output.get("afus_breakdown"),
            "recommended_framework": llm_output.get("recommended_framework"),
            "reasoning_pattern"    : llm_output.get("reasoning_pattern"),
            "reason"               : llm_output.get("reason"),
            "key_factors"          : llm_output.get("key_factors"),
            "alternative_framework": llm_output.get("alternative_framework"),
            "implementation_notes" : llm_output.get("implementation_notes"),
        },
        "model_used" : MODEL,
    }

    return jsonify(result), 200


@app.route("/signals-only", methods=["POST"])
def signals_only():
    """
    Debug endpoint — returns only the extracted signals without calling Groq.
    Useful for verifying signal extraction before running the full pipeline.
    """
    payload = request.get_json(silent=True)
    if not payload:
        return jsonify({"error": "Invalid JSON body."}), 400
    try:
        signals = extract_signals(payload)
    except Exception as e:
        return jsonify({"error": str(e)}), 422
    return jsonify({"signals": signals}), 200


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "═" * 65)
    print("  Phase 5 — Agentic Framework Selection  |  Flask + Groq")
    print("═" * 65)
    print(f"  Model    : {MODEL}")
    print(f"  Endpoint : POST http://localhost:5000/select-framework")
    print(f"  Debug    : POST http://localhost:5000/signals-only")
    print("═" * 65 + "\n")
    app.run(debug=True, host="0.0.0.0", port=5000)