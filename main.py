"""
ATME Orchestrator — rate-limit safe.
Changes vs previous version:
- Phase 3/4 runs SEQUENTIALLY (not parallel) to avoid TPM spikes
- 8s cooldown between Phase 2 and Phase 3/4
- 5s cooldown between Phase 3/4 and Phase 5
- Exponential backoff on all Groq calls
- intel_layer uses MAX_TOKENS=512 and THREAD_WORKERS=2
"""

import os, json, time, logging
from datetime import datetime, timezone

from flask import Flask, request, jsonify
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
from framework import (extract_signals, build_user_prompt,
                       call_groq as call_groq_framework,
                       SYSTEM_PROMPT as FRAMEWORK_SYSTEM_PROMPT)

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024
app.config["UPLOAD_FOLDER"]      = "uploads"
app.config["ALLOWED_EXTENSIONS"] = {"pdf","docx","txt","png","jpg","jpeg","md"}
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)


# ── Groq call with exponential backoff ────────────────────────────────────────
def groq_with_backoff(messages, max_retries=5, response_format=None, max_tokens=1200):
    delay  = 5
    kwargs = dict(model="llama-3.3-70b-versatile", messages=messages,
                  temperature=0.0, max_tokens=max_tokens)
    if response_format:
        kwargs["response_format"] = response_format
    for attempt in range(max_retries):
        try:
            return groq_client.chat.completions.create(**kwargs)
        except Exception as e:
            s = str(e)
            if ("429" in s or "rate_limit" in s.lower()) and attempt < max_retries - 1:
                logger.warning("Rate limit — waiting %ds (attempt %d/%d)", delay, attempt+1, max_retries)
                time.sleep(delay)
                delay = min(delay * 2, 60)
                continue
            raise


# ── Task decomposition ─────────────────────────────────────────────────────────
def generate_tasks_with_llm(extracted_text: str) -> dict:
    if not groq_client:
        raise ValueError("GROQ_API_KEY not configured.")
    prompt = f"""Break this workflow into atomic tasks, dependencies, execution order,
parallel tasks, and critical path.

Return STRICT JSON:
{{
  "tasks": [{{"task_id": "T1", "name": "task_name", "depends_on": []}}],
  "parallel_tasks": [],
  "critical_path": []
}}

Workflow:
{extracted_text[:1500]}"""
    r = groq_with_backoff(
        messages=[{"role":"system","content":"Return ONLY valid JSON."},
                  {"role":"user","content":prompt}],
        response_format={"type":"json_object"})
    return json.loads(r.choices[0].message.content)


# ── Agent assignment (rule-based, no LLM) ─────────────────────────────────────
def assign_agents(task_graph: dict) -> dict:
    RULES = {"PlannerAgent" :["assess","risk","decision","plan"],
             "CriticAgent"  :["verify","check","validate"],
             "HumanAgent"   :["approve","authorization"],
             "ExecutorAgent":[]}
    assignments = []
    for task in task_graph.get("tasks",[]):
        name  = task.get("name","").lower()
        agent = "ExecutorAgent"
        for ag, kws in RULES.items():
            if any(k in name for k in kws):
                agent = ag; break
        assignments.append({"task_id":task["task_id"],"task_name":task["name"],"agent":agent})
    return {"assignments": assignments}


# ── Manual recommendations ─────────────────────────────────────────────────────
def generate_manual_recommendations(afus_result: dict) -> dict:
    overall  = afus_result.get("afus_score", 0)
    safety   = afus_result.get("components",{}).get("safety",{}).get("score",0)
    domain   = afus_result.get("governance",{}).get("domain","general")
    thresh   = afus_result.get("governance",{}).get("applied_threshold",4.0)
    reasons  = afus_result.get("governance",{}).get("reasons",[])
    comps    = afus_result.get("components",{})

    SUGG = {"autonomy"   :"Reduce human intervention touchpoints; document all decision rules explicitly.",
            "feasibility":"Simplify integration requirements; audit available tooling before re-evaluation.",
            "utility"    :"Quantify time/cost savings; run a pilot to validate ROI.",
            "safety"     :"Address compliance gaps, tighten data controls, and add rollback mechanisms."}

    guidance = []
    for cn, cd in comps.items():
        sc = cd.get("score",0)
        if sc < 7.0:
            wp = [p for p,d in cd.get("parameters",{}).items()
                  if isinstance(d,dict) and d.get("score",10) < 6.0]
            guidance.append({"component":cn.title(),"score":sc,
                              "status":"Critical" if sc<5.5 else "Below threshold",
                              "weak_parameters":wp,"suggestion":SUGG.get(cn,"Review.")})

    steps = ["Document the current workflow in full, capturing all decision points and exceptions.",
             "Assign a human process owner responsible for each stage.",
             "Establish SLAs and escalation paths for every manual task.",
             "Set up an audit trail for all actions taken within the workflow."]
    if safety < 5.5:
        steps.insert(1,"Conduct a safety and risk review before any automation attempts.")
    if domain in ("healthcare","legal","finance"):
        steps.append(f"Engage your {domain} compliance team before automation.")

    roadmap = [f"Gap to threshold: {round(thresh - overall,2)} points.",
               "Re-evaluate after resolving component issues."]
    for cn, cd in comps.items():
        if cd.get("score",10) < 6.0:
            roadmap.append(f"Bring '{cn}' from {cd['score']} to >=6.0.")

    esc = {"healthcare":"Escalate to Clinical Informatics / Health IT governance committee.",
           "legal"     :"Escalate to Legal Operations / General Counsel office.",
           "finance"   :"Escalate to Finance Risk & Controls team."}
    return {
        "decision":"MANUAL",
        "summary":f"Workflow scored {overall}/10 (threshold:{thresh}) in '{domain}' domain.",
        "rejection_reasons":reasons,"overall_score":overall,"safety_score":safety,
        "domain":domain,"applied_threshold":thresh,
        "identified_weaknesses":afus_result.get("weaknesses",[]),
        "component_guidance":guidance,"recommended_manual_steps":steps,
        "improvement_roadmap":roadmap,
        "escalation_advice":esc.get(domain,"Escalate to automation centre-of-excellence team.")
    }


# ── Phase runners ──────────────────────────────────────────────────────────────
def run_phase1(file_path, file_type, filename):
    logger.info("Phase 1: AFUS Analysis")
    processor = DocumentProcessor()
    text, text_index, extract_meta = processor.process(file_path, file_type)
    domain = detect_domain_from_index(text_index)
    logger.info("  Domain:%s  threshold:%.2f", domain, DOMAIN_BASE_THRESHOLDS.get(domain,4.0))

    nlp = DeterministicNLPAnalyzer().analyze(text_index)
    llm = DeterministicLLMAnalyzer(groq_client).analyze(text, nlp)
    result = DeterministicAFUSCalculator().calculate(nlp, llm, text)
    gov    = decide_governance(result, domain)
    logger.info("  AFUS=%.2f  threshold=%.2f  decision=%s",
                result.overall_score, gov["applied_threshold"], gov["decision"])

    r = result.to_dict()
    r["governance"] = {"decision":gov["decision"],"domain":gov.get("domain","general"),
                       "reasons":gov.get("reasons",[]),"applied_threshold":gov.get("applied_threshold")}
    r["metadata"].update(filename=filename, file_type=file_type, extraction=extract_meta)
    return r


def run_phase2(afus_result):
    logger.info("Phase 2: Intelligence Extraction")
    report   = build_report_text(afus_result)
    parts    = parallel_extract(report)
    intel    = merge_intelligence(parts)
    return {"phase":"2","intelligence":intel,
            "provenance":{"source_filename":afus_result.get("metadata",{}).get("filename"),
                          "source_afus_score":afus_result.get("afus_score"),
                          "source_decision":afus_result.get("governance",{}).get("decision"),
                          "source_domain":afus_result.get("governance",{}).get("domain")}}


def run_phase34(afus_result, assignments):
    """Sequential — NOT parallel — to respect TPM limits."""
    logger.info("Phase 3&4: Agent Mapping + Workflow (sequential)")
    agent_mapping = build_agent_mapping(afus_result, assignments)
    logger.info("  Building workflow JSON...")
    wf_json = build_workflow_json(agent_mapping)
    logger.info("  Building workflow explanation...")
    wf_text = build_workflow_text(agent_mapping, wf_json)
    return {"pipeline":"Phases 3&4","phase3_agent_mapping":agent_mapping,
            "phase4":{"workflow_json":wf_json,"workflow_explanation":wf_text}}


def run_phase5(phase34_result):
    logger.info("Phase 5: Framework Selection")
    signals = extract_signals(phase34_result)
    prompt  = build_user_prompt(signals, phase34_result)
    out     = call_groq_framework(FRAMEWORK_SYSTEM_PROMPT, prompt)
    return {"pipeline":"Phase 5","domain":signals["domain"],"signals":signals,
            "output":{k:out.get(k) for k in ["afus_score","afus_breakdown",
                      "recommended_framework","reasoning_pattern","reason",
                      "key_factors","alternative_framework","implementation_notes"]}}


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status":"ok","service":"ATME Orchestrator — rate-limit safe",
                    "timestamp":datetime.now(timezone.utc).isoformat(),
                    "groq":"ready" if groq_client else "not configured",
                    "thresholds":DOMAIN_BASE_THRESHOLDS})


@app.route("/run-pipeline", methods=["POST"])
def run_pipeline():
    if "file" not in request.files:
        return jsonify({"error":"No file. Use multipart/form-data field 'file'."}), 400
    file = request.files["file"]
    if not file or file.filename == "":
        return jsonify({"error":"Empty file."}), 400
    if not allowed_file(file.filename):
        return jsonify({"error":f"Unsupported type: {file.filename}"}), 400

    t0        = datetime.now(timezone.utc)
    file_path = None
    try:
        filename  = secure_filename(file.filename)
        uname     = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{filename}"
        file_path = os.path.join(app.config["UPLOAD_FOLDER"], uname)
        file.save(file_path)
        ext       = filename.rsplit(".",1)[1].lower()
        ftype     = {"pdf":"PDF","docx":"DOCX","txt":"TXT","md":"MD",
                     "png":"IMAGE","jpg":"IMAGE","jpeg":"IMAGE"}.get(ext,"UNKNOWN")

        logger.info("="*55 + " PIPELINE START  %s", filename)

        # Phase 1
        afus  = run_phase1(file_path, ftype, filename)
        dec   = afus.get("governance",{}).get("decision","MANUAL").upper()
        if request.args.get("test_mode","").lower() == "true":
            logger.warning("TEST MODE — forcing AUTOMATION"); dec = "AUTOMATION"

        if dec == "MANUAL":
            logger.info("MANUAL path — stopping after Phase 1.")
            elapsed = round((datetime.now(timezone.utc)-t0).total_seconds(),2)
            r = {"pipeline":"ATME — Manual Review Required","timestamp":t0.isoformat(),
                 "processing_seconds":elapsed,
                 "automation_phases_skipped":["Phase 2","Task Decomposition",
                                              "Agent Assignment","Phase 3/4","Phase 5"]}
            r.update(afus)
            r["manual_recommendations"] = generate_manual_recommendations(afus)
            return jsonify(r), 200

        logger.info("AUTOMATION path — Phases 2 -> 3/4 -> 5")
        txt = afus.get("document",{}).get("extracted_text","")

        # Phase 2 (4 parallel LLM calls inside parallel_extract)
        p2 = run_phase2(afus)

        # Cooldown after Phase 2 before firing more LLM calls
        logger.info("Cooldown 8s after Phase 2 to respect TPM limit...")
        time.sleep(8)

        # Task decomp + assignment (1 LLM call)
        tg  = generate_tasks_with_llm(txt)
        ar  = assign_agents(tg)

        # Phase 3/4 sequential (3 LLM calls, one at a time)
        p34 = run_phase34(afus, ar.get("assignments",[]))

        # Cooldown before Phase 5
        logger.info("Cooldown 5s before Phase 5...")
        time.sleep(5)

        p5 = run_phase5(p34)

        elapsed = round((datetime.now(timezone.utc)-t0).total_seconds(),2)
        logger.info("="*55 + " PIPELINE COMPLETE %.2fs", elapsed)

        r = {"pipeline":"ATME — Full Automation Pipeline",
             "timestamp":t0.isoformat(),"processing_seconds":elapsed}
        r.update(afus)
        r["phase2_intelligence"]     = p2
        r["task_decomposition"]      = tg
        r["agent_assignments"]       = ar
        r["phase34_agents_workflow"] = p34
        r["phase5_framework"]        = p5
        return jsonify(r), 200

    except Exception as e:
        logger.exception("Pipeline error: %s", e)
        return jsonify({"error":"Pipeline failed.","detail":str(e)}), 500
    finally:
        if file_path and os.path.exists(file_path):
            os.remove(file_path)


@app.errorhandler(404)
def not_found(_): return jsonify({"error":"Route not found"}), 404
@app.errorhandler(405)
def method_not_allowed(_): return jsonify({"error":"Method not allowed"}), 405


if __name__ == "__main__":
    port = int(os.getenv("PORT","8000"))
    print(f"\n  ATME Orchestrator — rate-limit safe  |  http://0.0.0.0:{port}")
    print(f"  Groq: {'ready' if groq_client else 'NOT CONFIGURED'}")
    print("  POST /run-pipeline  |  GET /health\n")
    app.run(host="0.0.0.0", port=port, debug=False)