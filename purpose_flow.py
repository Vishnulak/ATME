"""
purpose_flow.py  —  Phase 3 & 4: Agent Mapping + Inter-Agent Workflow
Fixed: replaced parallel execution with sequential + retry to avoid Groq TPM limits.
"""

import os
import json
import time
import re
import logging
import concurrent.futures
from datetime import datetime, timezone
from flask import Flask, request, jsonify
from groq import Groq, RateLimitError
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("purpose_flow")

app    = Flask(__name__)
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

MODEL       = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
TEMPERATURE = float(os.environ.get("GROQ_TEMPERATURE", 0.3))


# ─────────────────────────────────────────────
# Rate-limit helpers
# ─────────────────────────────────────────────

def _parse_retry_after(error_message: str) -> float:
    """Extract wait time from Groq 429 message, fallback to 5s."""
    match = re.search(r"try again in ([\d.]+)s", error_message)
    if match:
        return float(match.group(1)) + 1.5   # small buffer on top
    return 6.0


def groq_json(system_prompt: str, user_prompt: str, max_retries: int = 6) -> dict:
    """Call Groq → JSON, with exponential-backoff retry on 429."""
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                temperature=TEMPERATURE,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_prompt},
                ],
            )
            raw = response.choices[0].message.content
            try:
                return json.loads(raw)
            except json.JSONDecodeError as e:
                raise ValueError(f"LLM returned invalid JSON: {e}\nRaw: {raw[:500]}")

        except RateLimitError as e:
            wait = _parse_retry_after(str(e))
            logger.warning("Rate limit (attempt %d/%d) — waiting %.1fs", attempt + 1, max_retries, wait)
            time.sleep(wait)

    raise RuntimeError(f"Groq rate limit persisted after {max_retries} retries.")


def groq_text(system_prompt: str, user_prompt: str, max_retries: int = 6) -> str:
    """Call Groq → plain text, with exponential-backoff retry on 429."""
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                temperature=TEMPERATURE,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_prompt},
                ],
            )
            return response.choices[0].message.content.strip()

        except RateLimitError as e:
            wait = _parse_retry_after(str(e))
            logger.warning("Rate limit (attempt %d/%d) — waiting %.1fs", attempt + 1, max_retries, wait)
            time.sleep(wait)

    raise RuntimeError(f"Groq rate limit persisted after {max_retries} retries.")


def run_parallel(*fns):
    """Parallel execution — use only when well within TPM budget."""
    with concurrent.futures.ThreadPoolExecutor() as pool:
        futures = [pool.submit(fn) for fn in fns]
        return [f.result() for f in futures]


def run_sequential(*fns, delay: float = 3.0):
    """
    Sequential execution with a pause between calls.
    Safer for Groq free-tier TPM limits (12 000 TPM).
    Each call typically uses ~800-1200 tokens, so 3s gap keeps you well under.
    """
    results = []
    for i, fn in enumerate(fns):
        results.append(fn())
        if i < len(fns) - 1:
            logger.info("Throttle: sleeping %.1fs before next Groq call...", delay)
            time.sleep(delay)
    return results


# ─────────────────────────────────────────────
# Phase 3 Prompt
# ─────────────────────────────────────────────

AGENT_MAPPING_SYSTEM = """
You are an expert AI systems architect. Given an AFUS analysis report and a task-assignment list,
produce a detailed agent capability mapping. Respond ONLY with a valid JSON object.

IMPORTANT: Do NOT create a separate entry per task. Consolidate all tasks assigned
to the same agent into ONE entry. Merge inputs, outputs, and tools across all their tasks.

Return a JSON object with key "agent_mapping" which is a list of objects — ONE per UNIQUE agent.
Each object must follow this schema exactly:

{
  "agent_name": "<name of the agent, derived from the assignment list>",
  "purpose": "<concise description of what this agent does across all its assigned tasks>",
  "tasks_assigned": ["<task_id>", ...],
  "task_names": ["<task_name>", ...],
  "inputs": ["<distinct input required by this agent>", ...],
  "outputs": ["<distinct output produced by this agent>", ...],
  "memory_required": <true | false>,
  "tool_access_needed": <true | false>,
  "tools": ["<tool name>", ...],
  "reasoning_depth": "<Low | Medium | High>",
  "autonomy_level": "<Full | Supervised | Human-in-the-Loop>",
  "confidence_threshold": <float between 0.0 and 1.0>,
  "escalation_target": "<name of agent to escalate to, or null if none>"
}

Derive all field values solely from the provided AFUS report and task assignments.
Do not invent agent names, tools, or tasks not present in the input.
"""


# ─────────────────────────────────────────────
# Phase 4 Prompts
# ─────────────────────────────────────────────

WORKFLOW_JSON_SYSTEM = """
You are an expert AI workflow architect. Given a consolidated agent mapping (one entry per agent),
generate a complete inter-agent workflow. Respond ONLY with a valid JSON object.

Return a JSON object that follows this schema exactly:

{
  "workflow_id": "<a unique workflow identifier derived from the domain>",
  "domain": "<domain extracted from the agent mapping context>",
  "workflow_steps": [
    {
      "step": <integer step number starting from 1>,
      "from_agent": "<sending agent, or START>",
      "to_agent": "<receiving agent, or END>",
      "trigger_condition": "<what causes this step>",
      "action": "<what the receiving agent does>",
      "decision_branch": {
        "confidence_threshold": <float 0.0-1.0>,
        "on_pass": "<next agent or END>",
        "on_fail": "<agent on failure>"
      },
      "escalation_path": "<agent to escalate to>",
      "feedback_loop": <true | false>,
      "feedback_target": "<agent receiving feedback, or null>"
    }
  ],
  "global_escalation": "<default escalation agent>",
  "completion_criteria": "<what constitutes success>"
}
"""

WORKFLOW_TEXT_SYSTEM = """
You are an expert AI workflow architect. Write a clear, professional plain-text explanation
of the workflow in 3 to 4 paragraphs covering: overall sequence, triggers, decision branching,
escalation, and feedback loops. Flowing prose only — no bullets, headers, or JSON terms.
"""


# ─────────────────────────────────────────────
# Core Build Functions
# ─────────────────────────────────────────────

def build_agent_mapping(afus_report: dict, assignments: list) -> dict:
    user_prompt = json.dumps(
        {"afus_report": afus_report, "task_assignments": assignments}, indent=2
    )
    return groq_json(AGENT_MAPPING_SYSTEM, user_prompt)


def build_workflow_json(agent_mapping: dict) -> dict:
    return groq_json(WORKFLOW_JSON_SYSTEM, json.dumps(agent_mapping, indent=2))


def build_workflow_text(agent_mapping: dict, workflow_json: dict) -> str:
    return groq_text(
        WORKFLOW_TEXT_SYSTEM,
        json.dumps({"agent_mapping": agent_mapping, "workflow_json": workflow_json}, indent=2),
    )


# ─────────────────────────────────────────────
# Summary formatter
# ─────────────────────────────────────────────

def format_workflow_summary(agent_mapping: dict, workflow_json: dict, workflow_text: str) -> str:
    lines = ["=" * 70, "AGENT PIPELINE SUMMARY",
             f"Domain  : {workflow_json.get('domain', 'N/A')}",
             f"Workflow: {workflow_json.get('workflow_id', 'N/A')}", "=" * 70,
             "\n[ PHASE 3 — AGENT CAPABILITY MAPPING ]\n"]

    for ag in agent_mapping.get("agent_mapping", []):
        lines += [
            f"  Agent             : {ag.get('agent_name', '')}",
            f"  Purpose           : {ag.get('purpose', '')}",
            f"  Tasks Assigned    : {', '.join(ag.get('task_names', ag.get('tasks_assigned', [])))}",
            f"  Inputs            : {', '.join(ag.get('inputs', []))}",
            f"  Outputs           : {', '.join(ag.get('outputs', []))}",
            f"  Tools             : {', '.join(ag.get('tools', [])) or 'None'}",
            f"  Memory Required   : {'Yes' if ag.get('memory_required') else 'No'}",
            f"  Reasoning Depth   : {ag.get('reasoning_depth', '')}",
            f"  Autonomy Level    : {ag.get('autonomy_level', '')}",
            f"  Confidence Thresh : {ag.get('confidence_threshold', '')}",
            f"  Escalates To      : {ag.get('escalation_target') or 'None'}",
            "",
        ]

    lines.append("[ PHASE 4 — INTER-AGENT WORKFLOW STEPS ]\n")
    for step in workflow_json.get("workflow_steps", []):
        branch  = step.get("decision_branch", {})
        fb_info = (f"  Feedback Loop     : Yes -> {step.get('feedback_target')}"
                   if step.get("feedback_loop") and step.get("feedback_target")
                   else "  Feedback Loop     : No")
        lines += [
            f"  Step {step.get('step')} : {step.get('from_agent')} --> {step.get('to_agent')}",
            f"  Trigger           : {step.get('trigger_condition', '')}",
            f"  Action            : {step.get('action', '')}",
            f"  On Pass (>={branch.get('confidence_threshold', '')}): {branch.get('on_pass', '')}",
            f"  On Fail           : {branch.get('on_fail', '')}",
            f"  Escalation Path   : {step.get('escalation_path', '')}",
            fb_info, "",
        ]

    lines += [
        f"  Global Escalation   : {workflow_json.get('global_escalation', 'N/A')}",
        f"  Completion Criteria : {workflow_json.get('completion_criteria', 'N/A')}",
        "\n[ WORKFLOW EXPLANATION ]\n", workflow_text, "\n" + "=" * 70,
    ]
    return "\n".join(lines)


# ─────────────────────────────────────────────
# Routes (standalone usage)
# ─────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "timestamp": datetime.now(timezone.utc).isoformat()})


@app.route("/phase3/agent-mapping", methods=["POST"])
def phase3_agent_mapping():
    body        = request.get_json(force=True)
    afus_report = body.get("afus_report", {})
    assignments = body.get("assignments", [])
    if not afus_report or not assignments:
        return jsonify({"error": "Both 'afus_report' and 'assignments' are required."}), 400
    try:
        result = build_agent_mapping(afus_report, assignments)
        return jsonify({"phase": "3 - Agent Allocation & Capability Mapping",
                        "timestamp": datetime.now(timezone.utc).isoformat(), **result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/phase4/workflow", methods=["POST"])
def phase4_workflow():
    body          = request.get_json(force=True)
    agent_mapping = body.get("agent_mapping", {})
    if not agent_mapping:
        return jsonify({"error": "'agent_mapping' is required."}), 400
    try:
        workflow_json = build_workflow_json(agent_mapping)
        time.sleep(3)
        text_result   = build_workflow_text(agent_mapping, workflow_json)
        return jsonify({"phase": "4 - Inter-Agent Workflow Generation",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "workflow_json": workflow_json,
                        "workflow_explanation": text_result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/pipeline/full", methods=["POST"])
def full_pipeline():
    body        = request.get_json(force=True)
    afus_report = body.get("afus_report", {})
    assignments = body.get("assignments", [])
    if not afus_report or not assignments:
        return jsonify({"error": "Both 'afus_report' and 'assignments' are required."}), 400
    try:
        t0            = datetime.now(timezone.utc)
        agent_mapping = build_agent_mapping(afus_report, assignments)
        workflow_json, text_result = run_sequential(
            lambda: build_workflow_json(agent_mapping),
            lambda: build_workflow_text(agent_mapping, {}),
            delay=3.0,
        )
        elapsed = (datetime.now(timezone.utc) - t0).total_seconds()
        return jsonify({"pipeline": "Phases 3 & 4", "timestamp": t0.isoformat(),
                        "processing_seconds": round(elapsed, 2),
                        "phase3_agent_mapping": agent_mapping,
                        "phase4": {"workflow_json": workflow_json,
                                   "workflow_explanation": text_result}})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/pipeline/summary", methods=["POST"])
def pipeline_summary():
    body        = request.get_json(force=True)
    afus_report = body.get("afus_report", {})
    assignments = body.get("assignments", [])
    if not afus_report or not assignments:
        return jsonify({"error": "Both 'afus_report' and 'assignments' are required."}), 400
    try:
        agent_mapping = build_agent_mapping(afus_report, assignments)
        workflow_json, text_result = run_sequential(
            lambda: build_workflow_json(agent_mapping),
            lambda: build_workflow_text(agent_mapping, {}),
            delay=3.0,
        )
        summary = format_workflow_summary(agent_mapping, workflow_json, text_result)
        return jsonify({"pipeline": "Phases 3 & 4 - Plain Text Summary",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "summary": summary})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5002))
    app.run(host="0.0.0.0", port=port, debug=False)