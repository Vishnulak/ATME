"""
ATME Orchestrator — token-budget-aware + integrated frontend.
Key improvements:
- TPD (daily token limit) errors FAIL FAST with retry-after message
- TPM (per-minute) errors use short backoff (max 3 retries, 5/10/20s)
- Phase 2 runs SEQUENTIALLY with 4s inter-call delay (was parallel)
- All prompts trimmed to <=800 chars, max_tokens capped at 600 per call
- Token usage logged per call
- Serves frontend HTML directly at /
"""

import os, re, json, time, logging
from datetime import datetime, timezone

from flask import Flask, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
from groq import Groq
from flask_cors import CORS

load_dotenv()

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%Y-%m-%dT%H:%M:%S")
logger = logging.getLogger("orchestrator")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
groq_client  = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

from governance import decide_governance, detect_domain_from_index, DOMAIN_BASE_THRESHOLDS

logger.info("=== ACTIVE GOVERNANCE THRESHOLDS ===")
for d, t in DOMAIN_BASE_THRESHOLDS.items():
    logger.info("  %-12s -> %.2f", d, t)
logger.info("=====================================")

from app import (DocumentProcessor, DeterministicNLPAnalyzer,
                 DeterministicLLMAnalyzer, DeterministicAFUSCalculator, allowed_file)
from intel_layer  import build_report_text, parallel_extract, merge_intelligence
from purpose_flow import build_agent_mapping, build_workflow_json, build_workflow_text
from img_workflow_lat import normalize_workflow, generate_agent_flow
from framework import (extract_signals, build_user_prompt,
                       call_groq as call_groq_framework,
                       SYSTEM_PROMPT as FRAMEWORK_SYSTEM_PROMPT)

app = Flask(__name__, static_folder="static", static_url_path="/static")
CORS(app, resources={r"/*": {"origins": "*"}})
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024
app.config["UPLOAD_FOLDER"]      = "uploads"
app.config["ALLOWED_EXTENSIONS"] = {"pdf", "docx", "txt", "png", "jpg", "jpeg", "md"}
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
GRAPHS_DIR = os.path.join("static", "graphs")
os.makedirs(GRAPHS_DIR, exist_ok=True)


# ── Serve Frontend ─────────────────────────────────────────────────────────────
@app.route("/", methods=["GET"])
def index():
    return send_from_directory(".", "index.html")


# ── Rate-limit error handling ──────────────────────────────────────────────────
class DailyLimitError(Exception):
    def __init__(self, msg, retry_after_seconds=None):
        super().__init__(msg)
        self.retry_after_seconds = retry_after_seconds


def _parse_retry_after(err_str):
    m = re.search(r'try again in\s+(?:(\d+)h)?(?:\s*(\d+)m)?(?:\s*([\d.]+)s)?', err_str, re.I)
    if not m:
        return None
    h, mn, s = (float(x or 0) for x in m.groups())
    total = int(h * 3600 + mn * 60 + s)
    return total if total > 0 else None


def _is_daily_limit(err_str):
    low = err_str.lower()
    return "tokens per day" in low or "per day" in low or "tpd" in low


# ── Groq call: fast-fail on TPD, short backoff on TPM ─────────────────────────
def groq_with_backoff(messages, max_retries=3, response_format=None,
                      max_tokens=600, label="groq"):
    delay = 5
    kwargs = dict(model="llama-3.3-70b-versatile", messages=messages,
                  temperature=0.0, max_tokens=max_tokens)
    if response_format:
        kwargs["response_format"] = response_format

    prompt_chars = sum(len(m.get("content", "")) for m in messages)
    logger.info("  [%s] prompt=%d chars  max_tokens=%d", label, prompt_chars, max_tokens)

    for attempt in range(max_retries):
        try:
            resp = groq_client.chat.completions.create(**kwargs)
            used = getattr(getattr(resp, "usage", None), "total_tokens", "?")
            logger.info("  [%s] OK  total_tokens=%s", label, used)
            return resp
        except Exception as e:
            s = str(e)
            if "429" in s or "rate_limit" in s.lower():
                if _is_daily_limit(s):
                    after = _parse_retry_after(s)
                    if after:
                        h, m_ = divmod(after, 3600)
                        m_, sec = divmod(m_, 60)
                        human = f"{h}h {m_}m {sec}s" if h else f"{m_}m {sec}s"
                    else:
                        human = "~24h"
                    msg = (f"Groq daily token quota exhausted. "
                           f"Resets in {human}. Please try again later.")
                    logger.error("  [%s] DAILY LIMIT: %s", label, msg)
                    raise DailyLimitError(msg, after)
                if attempt < max_retries - 1:
                    logger.warning("  [%s] TPM — retry in %ds (%d/%d)",
                                   label, delay, attempt + 1, max_retries)
                    time.sleep(delay)
                    delay = min(delay * 2, 30)
                    continue
            raise


# ── Sequential Phase-2 extraction ─────────────────────────────────────────────
def sequential_extract(report_text):
    keys = ["workflow_summary", "key_entities",
            "automation_opportunities", "risk_factors"]
    prompts = {
        "workflow_summary":
            "Summarise this workflow in 2-3 sentences.\n\n" + report_text[:600],
        "key_entities":
            "List key entities (systems, roles, data) — max 5, one line each.\n\n" + report_text[:500],
        "automation_opportunities":
            "Top 3 automation opportunities — one sentence each.\n\n" + report_text[:600],
        "risk_factors":
            "List up to 3 automation risk factors — one sentence each.\n\n" + report_text[:500],
    }

    results = {}
    for i, key in enumerate(keys):
        if i > 0:
            logger.info("  [intel-%d] 4s gap...", i + 1)
            time.sleep(4)
        try:
            resp = groq_with_backoff(
                messages=[
                    {"role": "system", "content": "You are a concise workflow analyst."},
                    {"role": "user",   "content": prompts[key]},
                ],
                max_tokens=250,
                label=f"intel-{i+1}",
            )
            results[key] = resp.choices[0].message.content.strip()
        except DailyLimitError:
            raise
        except Exception as ex:
            logger.warning("  [intel-%s] failed: %s", key, ex)
            results[key] = "(extraction unavailable)"
    return results


# ── Task decomposition ─────────────────────────────────────────────────────────
def generate_tasks_with_llm(extracted_text):
    if not groq_client:
        raise ValueError("GROQ_API_KEY not configured.")
    snippet = extracted_text[:800]
    prompt = (
        'Break this workflow into tasks. Return ONLY JSON: '
        '{"tasks":[{"task_id":"T1","name":"x","depends_on":[]}],'
        '"parallel_tasks":[],"critical_path":[]}\n\nWorkflow:\n' + snippet
    )
    r = groq_with_backoff(
        messages=[{"role": "system", "content": "Return ONLY valid JSON. No extra text."},
                  {"role": "user",   "content": prompt}],
        response_format={"type": "json_object"},
        max_tokens=500, label="task-decomp",
    )
    return json.loads(r.choices[0].message.content)


# ── Agent assignment (rule-based, zero LLM) ───────────────────────────────────
def assign_agents(task_graph):
    RULES = {
        "PlannerAgent":  ["assess", "risk", "decision", "plan"],
        "CriticAgent":   ["verify", "check", "validate"],
        "HumanAgent":    ["approve", "authorization"],
        "ExecutorAgent": [],
    }
    assignments = []
    for task in task_graph.get("tasks", []):
        name  = task.get("name", "").lower()
        agent = "ExecutorAgent"
        for ag, kws in RULES.items():
            if any(k in name for k in kws):
                agent = ag
                break
        assignments.append({"task_id": task["task_id"],
                             "task_name": task["name"], "agent": agent})
    return {"assignments": assignments}


# ── Manual recommendations (zero LLM) ─────────────────────────────────────────
def generate_manual_recommendations(afus_result):
    overall = afus_result.get("afus_score", 0)
    safety  = afus_result.get("components", {}).get("safety", {}).get("score", 0)
    domain  = afus_result.get("governance", {}).get("domain", "general")
    thresh  = afus_result.get("governance", {}).get("applied_threshold", 4.0)
    reasons = afus_result.get("governance", {}).get("reasons", [])
    comps   = afus_result.get("components", {})

    SUGG = {
        "autonomy":    "Reduce human-intervention touchpoints; document all decision rules.",
        "feasibility": "Simplify integrations; audit available tooling before re-evaluation.",
        "utility":     "Quantify time/cost savings; run a pilot to validate ROI.",
        "safety":      "Address compliance gaps, tighten data controls, add rollback mechanisms.",
    }
    guidance = []
    for cn, cd in comps.items():
        sc = cd.get("score", 0)
        if sc < 7.0:
            wp = [p for p, d in cd.get("parameters", {}).items()
                  if isinstance(d, dict) and d.get("score", 10) < 6.0]
            guidance.append({"component": cn.title(), "score": sc,
                              "status": "Critical" if sc < 5.5 else "Below threshold",
                              "weak_parameters": wp, "suggestion": SUGG.get(cn, "Review.")})

    steps = ["Document the current workflow fully, capturing all decision points.",
             "Assign a human process owner to each stage.",
             "Establish SLAs and escalation paths for every manual task.",
             "Set up an audit trail for all actions."]
    if safety < 5.5:
        steps.insert(1, "Conduct a safety and risk review before any automation attempts.")
    if domain in ("healthcare", "legal", "finance"):
        steps.append(f"Engage your {domain} compliance team before automation.")

    roadmap = [f"Gap to threshold: {round(thresh - overall, 2)} points.",
               "Re-evaluate after resolving component issues."]
    for cn, cd in comps.items():
        if cd.get("score", 10) < 6.0:
            roadmap.append(f"Bring '{cn}' from {cd['score']} to >=6.0.")

    esc = {"healthcare": "Escalate to Clinical Informatics / Health IT governance committee.",
           "legal":      "Escalate to Legal Operations / General Counsel office.",
           "finance":    "Escalate to Finance Risk & Controls team."}
    return {
        "decision":               "MANUAL",
        "summary":                f"Workflow scored {overall}/10 (threshold:{thresh}) in '{domain}' domain.",
        "rejection_reasons":      reasons, "overall_score": overall, "safety_score": safety,
        "domain":                 domain, "applied_threshold": thresh,
        "identified_weaknesses":  afus_result.get("weaknesses", []),
        "component_guidance":     guidance, "recommended_manual_steps": steps,
        "improvement_roadmap":    roadmap,
        "escalation_advice":      esc.get(domain, "Escalate to automation centre-of-excellence team."),
    }


# ── Phase runners ──────────────────────────────────────────────────────────────
# ── Workflow image generation ──────────────────────────────────────────────────
def generate_workflow_image(phase34_result, run_id):
    """
    Normalise phase34 output → build Graphviz diagram → save PNG.
    Returns the public URL path, or None if graphviz/data is unavailable.
    """
    try:
        flow_model = normalize_workflow(phase34_result)
        if not flow_model["agents"] or not flow_model["steps"]:
            logger.warning("  [graph] No agents/steps — skipping image generation")
            return None
        out_base = os.path.join(GRAPHS_DIR, f"workflow_{run_id}")
        rendered  = generate_agent_flow(flow_model, output_file=out_base)
        # graphviz appends .png → rendered == "static/graphs/workflow_<id>.png"
        public_url = "/" + rendered.replace("\\", "/")
        logger.info("  [graph] ✅  saved to %s", rendered)
        return public_url
    except Exception as ex:
        logger.warning("  [graph] Image generation failed: %s", ex)
        return None


def run_phase1(file_path, file_type, filename):
    logger.info("Phase 1: AFUS Analysis")
    processor = DocumentProcessor()
    text, text_index, extract_meta = processor.process(file_path, file_type)
    domain = detect_domain_from_index(text_index)
    logger.info("  Domain:%s  threshold:%.2f", domain, DOMAIN_BASE_THRESHOLDS.get(domain, 4.0))
    nlp    = DeterministicNLPAnalyzer().analyze(text_index)
    llm    = DeterministicLLMAnalyzer(groq_client).analyze(text, nlp)
    result = DeterministicAFUSCalculator().calculate(nlp, llm, text)
    gov    = decide_governance(result, domain)
    logger.info("  AFUS=%.2f  threshold=%.2f  decision=%s",
                result.overall_score, gov["applied_threshold"], gov["decision"])
    r = result.to_dict()
    r["governance"] = {"decision": gov["decision"], "domain": gov.get("domain", "general"),
                       "reasons": gov.get("reasons", []),
                       "applied_threshold": gov.get("applied_threshold")}
    r["metadata"].update(filename=filename, file_type=file_type, extraction=extract_meta)
    return r


def run_phase2(afus_result):
    logger.info("Phase 2: Intelligence Extraction (sequential 4s gaps)")
    report = build_report_text(afus_result)
    intel  = sequential_extract(report)
    return {"phase": "2", "intelligence": intel,
            "provenance": {"source_filename":   afus_result.get("metadata", {}).get("filename"),
                           "source_afus_score": afus_result.get("afus_score"),
                           "source_decision":   afus_result.get("governance", {}).get("decision"),
                           "source_domain":     afus_result.get("governance", {}).get("domain")}}


def run_phase34(afus_result, assignments):
    logger.info("Phase 3&4: Agent Mapping + Workflow (sequential)")
    agent_mapping = build_agent_mapping(afus_result, assignments)
    logger.info("  Building workflow JSON...")
    wf_json = build_workflow_json(agent_mapping)
    logger.info("  4s gap before workflow text...")
    time.sleep(4)
    logger.info("  Building workflow explanation...")
    wf_text = build_workflow_text(agent_mapping, wf_json)
    return {"pipeline": "Phases 3&4", "phase3_agent_mapping": agent_mapping,
            "phase4": {"workflow_json": wf_json, "workflow_explanation": wf_text}}


def run_phase5(phase34_result):
    logger.info("Phase 5: Framework Selection")
    signals = extract_signals(phase34_result)
    prompt  = build_user_prompt(signals, phase34_result)
    out     = call_groq_framework(FRAMEWORK_SYSTEM_PROMPT, prompt)
    return {"pipeline": "Phase 5", "domain": signals["domain"], "signals": signals,
            "output": {k: out.get(k) for k in ["afus_score", "afus_breakdown",
                       "recommended_framework", "reasoning_pattern", "reason",
                       "key_factors", "alternative_framework", "implementation_notes"]}}


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/static/graphs/<path:filename>")
def serve_graph(filename):
    """Serve generated workflow PNG files."""
    return send_from_directory(GRAPHS_DIR, filename)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "ATME Orchestrator — token-budget-aware",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "groq": "ready" if groq_client else "not configured",
                    "thresholds": DOMAIN_BASE_THRESHOLDS})


@app.route("/run-pipeline", methods=["POST"])
def run_pipeline():
    if "file" not in request.files:
        return jsonify({"error": "No file. Use multipart/form-data field 'file'."}), 400
    file = request.files["file"]
    if not file or file.filename == "":
        return jsonify({"error": "Empty file."}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": f"Unsupported type: {file.filename}"}), 400

    t0 = datetime.now(timezone.utc)
    file_path = None
    try:
        filename  = secure_filename(file.filename)
        uname     = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{filename}"
        file_path = os.path.join(app.config["UPLOAD_FOLDER"], uname)
        file.save(file_path)
        ext   = filename.rsplit(".", 1)[1].lower()
        ftype = {"pdf": "PDF", "docx": "DOCX", "txt": "TXT", "md": "MD",
                 "png": "IMAGE", "jpg": "IMAGE", "jpeg": "IMAGE"}.get(ext, "UNKNOWN")

        logger.info("=" * 55 + " PIPELINE START  %s", filename)

        # Phase 1
        afus = run_phase1(file_path, ftype, filename)
        dec  = afus.get("governance", {}).get("decision", "MANUAL").upper()
        if request.args.get("test_mode", "").lower() == "true":
            logger.warning("TEST MODE — forcing AUTOMATION")
            dec = "AUTOMATION"

        if dec == "MANUAL":
            logger.info("MANUAL path — stopping after Phase 1.")
            elapsed = round((datetime.now(timezone.utc) - t0).total_seconds(), 2)
            r = {"pipeline": "ATME — Manual Review Required", "timestamp": t0.isoformat(),
                 "processing_seconds": elapsed,
                 "automation_phases_skipped": ["Phase 2", "Task Decomp",
                                               "Agent Assignment", "Phase 3/4", "Phase 5"]}
            r.update(afus)
            r["manual_recommendations"] = generate_manual_recommendations(afus)
            return jsonify(r), 200

        logger.info("AUTOMATION path — Phases 2 -> 3/4 -> 5")
        txt = afus.get("document", {}).get("extracted_text", "")

        # Phase 2
        p2 = run_phase2(afus)
        logger.info("Cooldown 6s after Phase 2...")
        time.sleep(6)

        # Task decomp + assignment
        tg = generate_tasks_with_llm(txt)
        ar = assign_agents(tg)
        logger.info("Cooldown 4s before Phase 3/4...")
        time.sleep(4)

        # Phase 3/4
        p34 = run_phase34(afus, ar.get("assignments", []))

        # Generate workflow image (non-blocking — failure won't stop pipeline)
        run_id    = datetime.now().strftime("%Y%m%d_%H%M%S")
        image_url = generate_workflow_image(p34, run_id)

        logger.info("Cooldown 5s before Phase 5...")
        time.sleep(5)

        # Phase 5
        p5 = run_phase5(p34)

        elapsed = round((datetime.now(timezone.utc) - t0).total_seconds(), 2)
        logger.info("=" * 55 + " PIPELINE COMPLETE %.2fs", elapsed)

        r = {"pipeline": "ATME — Full Automation Pipeline",
             "timestamp": t0.isoformat(), "processing_seconds": elapsed}
        r.update(afus)
        r["phase2_intelligence"]     = p2
        r["task_decomposition"]      = tg
        r["agent_assignments"]       = ar
        r["phase34_agents_workflow"] = p34
        r["phase5_framework"]        = p5
        r["workflow_image_url"]      = image_url   # None if graphviz unavailable
        return jsonify(r), 200

    except DailyLimitError as e:
        after = e.retry_after_seconds
        if after:
            h, m_ = divmod(after, 3600)
            m_, s  = divmod(m_, 60)
            human  = f"{h}h {m_}m {s}s" if h else f"{m_}m {s}s"
        else:
            human = "~24h"
        logger.error("Daily quota exceeded. Retry in %s.", human)
        return jsonify({
            "error":       "Groq daily token quota exhausted.",
            "detail":      str(e),
            "retry_after": human,
            "suggestion":  "Wait for your quota to reset, or upgrade to Groq Dev Tier.",
        }), 429

    except Exception as e:
        logger.exception("Pipeline error: %s", e)
        return jsonify({"error": "Pipeline failed.", "detail": str(e)}), 500

    finally:
        if file_path and os.path.exists(file_path):
            os.remove(file_path)


@app.errorhandler(404)
def not_found(_): return jsonify({"error": "Route not found"}), 404
@app.errorhandler(405)
def method_not_allowed(_): return jsonify({"error": "Method not allowed"}), 405


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    print(f"\n  ATME Orchestrator — token-budget-aware  |  http://0.0.0.0:{port}")
    print(f"  Frontend : http://localhost:{port}/")
    print(f"  Pipeline : POST http://localhost:{port}/run-pipeline")
    print(f"  Health   : GET  http://localhost:{port}/health")
    print(f"  Groq     : {'ready' if groq_client else 'NOT CONFIGURED'}\n")
    app.run(host="0.0.0.0", port=port, debug=False)