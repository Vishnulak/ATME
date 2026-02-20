import os
import json
import hashlib
import re
from datetime import datetime
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict, Counter
import concurrent.futures
from functools import lru_cache
import threading

from dotenv import load_dotenv
load_dotenv()

from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename

import PyPDF2
import pdfplumber
from docx import Document as DocxDocument
import pytesseract
from PIL import Image

import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from langdetect import detect
import spacy

from groq import Groq

# ──────────────────────────────────────────────────────────────────────────────
# SINGLE SOURCE OF TRUTH — governance imported from ONE place only
# ──────────────────────────────────────────────────────────────────────────────
from governance import decide_governance, detect_domain_from_index

# Download NLTK resources
REQUIRED_NLTK = ['punkt', 'stopwords', 'averaged_perceptron_tagger', 'punkt_tab']
for resource in REQUIRED_NLTK:
    try:
        nltk.data.find(f'tokenizers/{resource}')
    except LookupError:
        try:
            nltk.download(resource, quiet=True)
        except Exception:
            pass

try:
    nlp_spacy = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
except Exception:
    print("⚠️  spaCy model not found. Install: python -m spacy download en_core_web_sm")
    nlp_spacy = None


# ================================
# DETERMINISTIC CACHE
# ================================

class DeterministicCache:
    def __init__(self, maxsize=100):
        self.cache   = {}
        self.maxsize = maxsize
        self.lock    = threading.RLock()

    def get(self, key):
        with self.lock:
            return self.cache.get(key)

    def set(self, key, value):
        with self.lock:
            if len(self.cache) >= self.maxsize and key not in self.cache:
                oldest_key = next(iter(self.cache))
                del self.cache[oldest_key]
            self.cache[key] = value

    def clear(self):
        with self.lock:
            self.cache.clear()


# ================================
# DATA MODELS
# ================================

@dataclass
class ParameterScore:
    name      : str
    score     : float
    reasoning : str

    def to_dict(self):
        return {"score": round(self.score, 2), "reasoning": self.reasoning}


@dataclass
class ComponentScore:
    name       : str
    score      : float
    parameters : Dict[str, ParameterScore]

    def to_dict(self):
        return {
            "score"     : round(self.score, 2),
            "parameters": {k: v.to_dict() for k, v in self.parameters.items()},
        }


@dataclass
class AFUSResult:
    overall_score  : float
    components     : Dict[str, ComponentScore]
    recommendation : str
    strengths      : List[str]
    weaknesses     : List[str]
    extracted_text : str
    metadata       : Dict[str, Any]

    def to_dict(self):
        return {
            "afus_score"    : round(self.overall_score, 2),
            "recommendation": self.recommendation,
            "components"    : {
                k: self.components[k].to_dict()
                for k in ["autonomy", "feasibility", "utility", "safety"]
            },
            "strengths" : self.strengths,
            "weaknesses": self.weaknesses,
            "document"  : {
                "extracted_text": self.extracted_text,
                "text_length"   : len(self.extracted_text),
                "word_count"    : len(self.extracted_text.split()),
            },
            "metadata": self.metadata,
        }


# ================================
# CONFIGURATION
# ================================

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024
app.config["UPLOAD_FOLDER"]      = "uploads"
app.config["ALLOWED_EXTENSIONS"] = {"pdf", "docx", "txt", "png", "jpg", "jpeg", "md"}

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
groq_client  = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

ANALYSIS_CACHE = DeterministicCache(maxsize=100)
LLM_CACHE      = DeterministicCache(maxsize=50)


# ================================
# PRE-COMPILED PATTERNS & CONSTANTS
# ================================

COMPILED_PATTERNS = {
    "time_estimates": re.compile(r"(\d+(?:\.\d+)?)\s*(hour|minute|day|week|month|year)s?", re.IGNORECASE),
    "percentages"   : re.compile(r"(\d+(?:\.\d+)?)\s*%"),
    "costs"         : re.compile(r"\$\s*(\d+(?:,\d{3})*(?:\.\d{2})?)"),
    "volumes"       : re.compile(r"(\d+(?:,\d{3})*)\s*(record|user|transaction|document|file)s?", re.IGNORECASE),
}

KEYWORD_SETS = {
    "manual"     : frozenset(["manual", "manually", "by hand", "human", "person", "staff"]),
    "automation" : frozenset(["automate", "automated", "automation", "script", "api", "automatic"]),
    "approval"   : frozenset(["approve", "approval", "review", "sign-off", "authorize", "validate"]),
    "error"      : frozenset(["error", "mistake", "incorrect", "failure", "crash", "bug"]),
    "quality"    : frozenset(["quality", "accuracy", "accurate", "consistent", "reliable", "precise"]),
    "cost"       : frozenset(["cost", "expensive", "save", "reduce", "efficiency", "cheap"]),
    "time"       : frozenset(["time", "hours", "consuming", "slow", "lengthy", "quick", "fast"]),
    "complex"    : frozenset(["complex", "complicated", "difficult", "advanced", "sophisticated"]),
    "simple"     : frozenset(["simple", "straightforward", "easy", "basic", "trivial"]),
    "compliance" : frozenset(["regulation", "compliance", "legal", "gdpr", "hipaa", "sox", "audit"]),
    "sensitive"  : frozenset(["pii", "personal", "private", "confidential", "sensitive", "secret"]),
    "integration": frozenset(["integrate", "api", "webhook", "connector", "endpoint", "interface"]),
    "scalable"   : frozenset(["scale", "scalable", "volume", "throughput", "grow", "expand"]),
}


# ================================
# TEXT INDEX BUILDER
# ================================

class TextIndexBuilder:
    @staticmethod
    @lru_cache(maxsize=100)
    def build_index(text_hash: str, text: str) -> Dict[str, Any]:
        text_lower    = text.lower()
        words         = text_lower.split()
        token_counter = Counter(words)

        keyword_counts = {
            category: sum(token_counter.get(kw, 0) for kw in keywords)
            for category, keywords in KEYWORD_SETS.items()
        }

        patterns = {
            name: pattern.findall(text if name == "costs" else text_lower)
            for name, pattern in COMPILED_PATTERNS.items()
        }

        return {
            "text_lower"    : text_lower,
            "token_counter" : token_counter,
            "keyword_counts": keyword_counts,
            "patterns"      : patterns,
            "word_count"    : len(words),
            "char_count"    : len(text),
        }


# ================================
# DOCUMENT PROCESSOR
# ================================

class DocumentProcessor:
    def __init__(self):
        self.nlp = nlp_spacy

    def process(self, file_path: str, file_type: str) -> Tuple[str, Dict, Dict]:
        print("\n📄 STAGE 1: DOCUMENT PROCESSING")
        text, extraction_metadata = self._extract_text(file_path, file_type)

        if len(text) < 50:
            raise ValueError("Insufficient text extracted (minimum 50 characters)")

        print("   🔍 Building text index...")
        text_hash  = hashlib.sha256(text.encode()).hexdigest()
        text_index = TextIndexBuilder.build_index(text_hash, text)

        print(f"   ✅ Extracted {len(text)} chars, {text_index['word_count']} words")
        return text, text_index, extraction_metadata

    def _extract_text(self, file_path: str, file_type: str) -> Tuple[str, Dict]:
        if file_type == "PDF":
            return self._extract_pdf(file_path)
        elif file_type == "DOCX":
            return self._extract_docx(file_path)
        elif file_type in ("TXT", "MD"):
            return self._extract_txt(file_path)
        elif file_type == "IMAGE":
            return self._extract_image(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")

    def _extract_pdf(self, file_path: str) -> Tuple[str, Dict]:
        text_parts = []
        metadata   = {"page_count": 0, "extraction_method": "pdfplumber"}
        try:
            with pdfplumber.open(file_path) as pdf:
                metadata["page_count"] = len(pdf.pages)
                for page in pdf.pages:
                    page_text = page.extract_text() or ""
                    for table in (page.extract_tables() or [])[:3]:
                        page_text += "\n[TABLE]\n" + "\n".join(
                            " | ".join(str(c) if c else "" for c in row)
                            for row in table[:20] if row
                        ) + "\n[/TABLE]\n"
                    text_parts.append(page_text)
            return "\n".join(text_parts), metadata
        except Exception:
            with open(file_path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                metadata.update(page_count=len(reader.pages), extraction_method="PyPDF2_fallback")
                text = "\n".join(p.extract_text() or "" for p in reader.pages)
            return text, metadata

    def _extract_docx(self, file_path: str) -> Tuple[str, Dict]:
        doc        = DocxDocument(file_path)
        text_parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables[:5]:
            text_parts.append(
                "\n[TABLE]\n"
                + "\n".join(" | ".join(c.text.strip() for c in row.cells) for row in table.rows[:20])
                + "\n[/TABLE]\n"
            )
        return "\n".join(text_parts), {
            "paragraph_count": len(doc.paragraphs),
            "table_count"    : len(doc.tables),
        }

    def _extract_txt(self, file_path: str) -> Tuple[str, Dict]:
        for enc in ("utf-8", "latin-1"):
            try:
                with open(file_path, "r", encoding=enc) as f:
                    return f.read(), {"encoding": enc}
            except UnicodeDecodeError:
                continue
        raise ValueError("Could not decode text file")

    def _extract_image(self, file_path: str) -> Tuple[str, Dict]:
        img  = Image.open(file_path)
        text = pytesseract.image_to_string(img)
        return text, {"image_size": img.size, "format": img.format}


# ================================
# DETERMINISTIC NLP ANALYZER
# ================================

class DeterministicNLPAnalyzer:
    SCORING_RULES = {
        "autonomy": {
            "human_intervention_required": {
                "positive": KEYWORD_SETS["automation"],
                "negative": KEYWORD_SETS["manual"] | KEYWORD_SETS["approval"],
                "weight": 0.30, "baseline": 5.0,
            },
            "decision_complexity": {
                "positive": KEYWORD_SETS["simple"],
                "negative": KEYWORD_SETS["complex"],
                "weight": 0.30, "baseline": 5.0,
            },
            "tool_availability": {
                "positive": KEYWORD_SETS["automation"] | KEYWORD_SETS["integration"],
                "negative": frozenset(["unavailable", "missing", "manual"]),
                "weight": 0.25, "baseline": 5.0,
            },
            "data_accessibility": {
                "positive": KEYWORD_SETS["integration"] | frozenset(["accessible", "available", "structured"]),
                "negative": frozenset(["unavailable", "scattered", "manual"]),
                "weight": 0.15, "baseline": 5.0,
            },
        },
        "feasibility": {
            "technical_complexity": {
                "positive": KEYWORD_SETS["simple"],
                "negative": KEYWORD_SETS["complex"],
                "weight": 0.30, "baseline": 5.0,
            },
            "integration_effort": {
                "positive": KEYWORD_SETS["integration"] | frozenset(["ready", "available"]),
                "negative": frozenset(["difficult", "impossible", "custom"]),
                "weight": 0.30, "baseline": 5.0,
            },
            "resource_requirements": {
                "positive": frozenset(["cheap", "affordable", "minimal"]),
                "negative": KEYWORD_SETS["cost"] | frozenset(["expensive", "costly"]),
                "weight": 0.25, "baseline": 5.0,
            },
            "maintenance_burden": {
                "positive": frozenset(["stable", "reliable", "simple"]),
                "negative": frozenset(["maintain", "update", "complex"]),
                "weight": 0.15, "baseline": 5.0,
            },
        },
        "utility": {
            "time_savings": {
                "positive": KEYWORD_SETS["time"] | frozenset(["save", "fast", "quick"]),
                "negative": frozenset(["slow", "lengthy", "time-consuming"]),
                "weight": 0.35, "baseline": 5.0,
            },
            "cost_reduction": {
                "positive": frozenset(["save", "reduce", "cheaper", "efficiency"]),
                "negative": frozenset(["expensive", "costly", "increase"]),
                "weight": 0.35, "baseline": 5.0,
            },
            "quality_improvement": {
                "positive": KEYWORD_SETS["quality"],
                "negative": KEYWORD_SETS["error"],
                "weight": 0.20, "baseline": 5.0,
            },
            "scalability_value": {
                "positive": KEYWORD_SETS["scalable"],
                "negative": frozenset(["limited", "bottleneck", "constraint"]),
                "weight": 0.10, "baseline": 5.0,
            },
        },
        "safety": {
            "error_impact": {
                "positive": frozenset(["safe", "minimal", "low-risk"]),
                "negative": KEYWORD_SETS["error"] | frozenset(["critical", "catastrophic", "dangerous"]),
                "weight": 0.40, "baseline": 7.0,
            },
            "compliance_risk": {
                "positive": frozenset(["compliant", "certified", "approved"]),
                "negative": KEYWORD_SETS["compliance"],
                "weight": 0.30, "baseline": 7.0,
            },
            "data_sensitivity": {
                "positive": frozenset(["public", "non-sensitive", "anonymous"]),
                "negative": KEYWORD_SETS["sensitive"],
                "weight": 0.20, "baseline": 7.0,
            },
            "reversibility": {
                "positive": frozenset(["undo", "rollback", "reverse", "restore"]),
                "negative": frozenset(["irreversible", "permanent", "destructive"]),
                "weight": 0.10, "baseline": 5.0,
            },
        },
    }

    def analyze(self, text_index: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
        print("\n🔍 STAGE 2: DETERMINISTIC NLP ANALYSIS")
        token_counter = text_index["token_counter"]
        word_count    = text_index["word_count"]
        results       = {}

        for component, parameters in self.SCORING_RULES.items():
            results[component] = {}
            for param_name, config in parameters.items():
                pos = sum(token_counter.get(kw, 0) for kw in config["positive"])
                neg = sum(token_counter.get(kw, 0) for kw in config["negative"])
                if word_count > 0:
                    net = ((pos - neg) / word_count) * 1000
                else:
                    net = 0
                score = max(0, min(10, config["baseline"] + net * 0.5))
                results[component][param_name] = round(score, 2)

        print("   ✅ NLP scores calculated (deterministic)")
        return results


# ================================
# DETERMINISTIC LLM ANALYZER
# ================================

class DeterministicLLMAnalyzer:
    def __init__(self, client):
        self.client = client

    def analyze(self, text: str, nlp_baseline: Dict) -> Optional[Dict]:
        print("\n🤖 STAGE 3: LLM ANALYSIS (DETERMINISTIC)")
        if not self.client:
            print("   ⚠️  LLM not available, using NLP baseline")
            return None

        text_hash     = hashlib.sha256(text.encode()).hexdigest()
        cached_result = LLM_CACHE.get(text_hash)
        if cached_result:
            print("   ✅ Using cached LLM response")
            return cached_result

        try:
            truncated = text[:4000]
            prompt    = f"""Analyze this workflow document and provide AFUS scores (0-10 scale).

DOCUMENT:
{truncated}

Provide scores for all 16 parameters:

AUTONOMY:
- human_intervention_required (0=fully automated, 10=fully manual)
- decision_complexity (0=simple rules, 10=expert judgment)
- tool_availability (0=no tools, 10=complete automation)
- data_accessibility (0=unavailable, 10=fully accessible)

FEASIBILITY:
- technical_complexity (0=simple, 10=very complex)
- integration_effort (0=minimal, 10=extensive)
- resource_requirements (0=minimal, 10=extensive)
- maintenance_burden (0=minimal, 10=high)

UTILITY:
- time_savings (0=none, 10=significant)
- cost_reduction (0=none, 10=significant)
- quality_improvement (0=none, 10=major)
- scalability_value (0=not scalable, 10=highly scalable)

SAFETY:
- error_impact (0=catastrophic, 10=minimal)
- compliance_risk (0=high regulation, 10=minimal)
- data_sensitivity (0=highly sensitive, 10=public)
- reversibility (0=irreversible, 10=fully reversible)

Return ONLY valid JSON:
{{
  "autonomy": {{
    "human_intervention_required": {{"score": X, "reasoning": "..."}},
    "decision_complexity": {{"score": X, "reasoning": "..."}},
    "tool_availability": {{"score": X, "reasoning": "..."}},
    "data_accessibility": {{"score": X, "reasoning": "..."}}
  }},
  "feasibility": {{
    "technical_complexity": {{"score": X, "reasoning": "..."}},
    "integration_effort": {{"score": X, "reasoning": "..."}},
    "resource_requirements": {{"score": X, "reasoning": "..."}},
    "maintenance_burden": {{"score": X, "reasoning": "..."}}
  }},
  "utility": {{
    "time_savings": {{"score": X, "reasoning": "..."}},
    "cost_reduction": {{"score": X, "reasoning": "..."}},
    "quality_improvement": {{"score": X, "reasoning": "..."}},
    "scalability_value": {{"score": X, "reasoning": "..."}}
  }},
  "safety": {{
    "error_impact": {{"score": X, "reasoning": "..."}},
    "compliance_risk": {{"score": X, "reasoning": "..."}},
    "data_sensitivity": {{"score": X, "reasoning": "..."}},
    "reversibility": {{"score": X, "reasoning": "..."}}
  }}
}}"""

            response = self.client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": "You are a workflow analyst. Return ONLY valid JSON with scores 0-10."},
                    {"role": "user",   "content": prompt},
                ],
                temperature=0,
                max_tokens=2000,
                response_format={"type": "json_object"},
            )

            result = json.loads(response.choices[0].message.content)
            LLM_CACHE.set(text_hash, result)
            print("   ✅ LLM analysis complete (cached)")
            return result

        except Exception as e:
            print(f"   ⚠️  LLM analysis failed: {e}")
            return None


# ================================
# DETERMINISTIC AFUS CALCULATOR
# ================================

class DeterministicAFUSCalculator:
    COMPONENT_WEIGHTS = {
        "autonomy"   : 0.25,
        "feasibility": 0.25,
        "utility"    : 0.30,
        "safety"     : 0.20,
    }

    PARAMETER_WEIGHTS = {
        "autonomy": {
            "human_intervention_required": 0.30,
            "decision_complexity"        : 0.30,
            "tool_availability"          : 0.25,
            "data_accessibility"         : 0.15,
        },
        "feasibility": {
            "technical_complexity"  : 0.30,
            "integration_effort"    : 0.30,
            "resource_requirements" : 0.25,
            "maintenance_burden"    : 0.15,
        },
        "utility": {
            "time_savings"        : 0.35,
            "cost_reduction"      : 0.35,
            "quality_improvement" : 0.20,
            "scalability_value"   : 0.10,
        },
        "safety": {
            "error_impact"      : 0.40,
            "compliance_risk"   : 0.30,
            "data_sensitivity"  : 0.20,
            "reversibility"     : 0.10,
        },
    }

    def calculate(self, nlp_scores: Dict, llm_scores: Optional[Dict], text: str) -> AFUSResult:
        print("\n📊 STAGE 4: DETERMINISTIC AFUS CALCULATION")
        components = {}

        for component_name in ["autonomy", "feasibility", "utility", "safety"]:
            parameters      = {}
            component_score = 0.0
            nlp_params      = nlp_scores.get(component_name, {})
            llm_params      = llm_scores.get(component_name, {}) if llm_scores else {}

            for param_name, weight in self.PARAMETER_WEIGHTS[component_name].items():
                nlp_score = nlp_params.get(param_name, 5.0)
                llm_data  = llm_params.get(param_name, {})
                llm_score = llm_data.get("score") if isinstance(llm_data, dict) else None

                if llm_score is not None:
                    final_score = llm_score * 0.70 + nlp_score * 0.30
                    reasoning   = llm_data.get("reasoning", "LLM analysis")[:200]
                else:
                    final_score = nlp_score
                    reasoning   = "NLP keyword-based analysis"

                final_score = max(0, min(10, final_score))
                parameters[param_name] = ParameterScore(
                    name=param_name, score=round(final_score, 2), reasoning=reasoning
                )
                component_score += final_score * weight

            components[component_name] = ComponentScore(
                name=component_name, score=round(component_score, 2), parameters=parameters
            )

        overall_score = sum(
            comp.score * self.COMPONENT_WEIGHTS[comp.name]
            for comp in components.values()
        )

        if overall_score >= 8.0:
            recommendation = "STRONGLY RECOMMENDED - Excellent candidate for agentic automation"
        elif overall_score >= 7.0:
            recommendation = "HIGHLY RECOMMENDED - Good automation potential"
        elif overall_score >= 6.0:
            recommendation = "RECOMMENDED - Moderate automation benefits"
        elif overall_score >= 5.0:
            recommendation = "CONDITIONAL - Evaluate specific use cases carefully"
        else:
            recommendation = "NOT RECOMMENDED - Low automation suitability"

        strengths  = [c.name.title() for c in components.values() if c.score >= 7.0] or ["None identified"]
        weaknesses = [c.name.title() for c in components.values() if c.score  < 5.0] or ["None identified"]

        metadata = {
            "analysis_method": "NLP + LLM (deterministic)" if llm_scores else "NLP only (deterministic)",
            "timestamp"      : datetime.utcnow().isoformat(),
            "version"        : "7.1-fixed",
        }

        print(f"\n{'='*70}")
        print(f"🎯 AFUS SCORE: {overall_score:.2f}/10")
        print(f"   Autonomy:    {components['autonomy'].score:.2f}")
        print(f"   Feasibility: {components['feasibility'].score:.2f}")
        print(f"   Utility:     {components['utility'].score:.2f}")
        print(f"   Safety:      {components['safety'].score:.2f}")
        print(f"   Recommendation: {recommendation}")
        print(f"{'='*70}")

        return AFUSResult(
            overall_score=round(overall_score, 2),
            components=components,
            recommendation=recommendation,
            strengths=strengths,
            weaknesses=weaknesses,
            extracted_text=text,
            metadata=metadata,
        )


# ================================
# FLASK API
# ================================

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in app.config["ALLOWED_EXTENSIONS"]


@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({
        "status" : "healthy",
        "service": "ATME v7.1 - Fixed threshold import",
        "version": "7.1",
        "groq_configured": groq_client is not None,
    }), 200


@app.route("/analyze", methods=["POST"])
def analyze_workflow():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type"}), 400

    print("\n" + "="*80)
    print(f"📄 ATME v7.1 ANALYSIS: {file.filename}")
    print("="*80)

    file_path  = None
    start_time = datetime.now()

    try:
        filename        = secure_filename(file.filename)
        unique_filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{filename}"
        file_path       = os.path.join(app.config["UPLOAD_FOLDER"], unique_filename)
        file.save(file_path)

        file_ext  = filename.rsplit(".", 1)[1].lower()
        file_type = {
            "pdf": "PDF", "docx": "DOCX", "txt": "TXT",
            "md": "MD", "png": "IMAGE", "jpg": "IMAGE", "jpeg": "IMAGE",
        }.get(file_ext, "UNKNOWN")

        with open(file_path, "rb") as f:
            file_hash = hashlib.sha256(f.read()).hexdigest()

        cached = ANALYSIS_CACHE.get(file_hash)
        if cached:
            print("   ✅ Cache hit")
            os.remove(file_path)
            return jsonify(cached), 200

        processor                          = DocumentProcessor()
        text, text_index, extract_meta    = processor.process(file_path, file_type)

        domain = detect_domain_from_index(text_index)
        print(f"🌐 Detected Domain: {domain}")

        nlp_scores = DeterministicNLPAnalyzer().analyze(text_index)
        llm_scores = DeterministicLLMAnalyzer(groq_client).analyze(text, nlp_scores)

        result     = DeterministicAFUSCalculator().calculate(nlp_scores, llm_scores, text)
        governance = decide_governance(result, domain)

        processing_time = (datetime.now() - start_time).total_seconds()

        response = result.to_dict()
        response["governance"] = {
            "decision"          : governance["decision"],
            "domain"            : governance.get("domain", "general"),
            "reasons"           : governance.get("reasons", []),
            "applied_threshold" : governance.get("applied_threshold"),
        }
        response["metadata"]["filename"]         = filename
        response["metadata"]["file_type"]        = file_type
        response["metadata"]["processing_time_seconds"] = round(processing_time, 2)
        response["metadata"]["extraction"]       = extract_meta

        ANALYSIS_CACHE.set(file_hash, response)
        os.remove(file_path)

        print(f"\n✅ ANALYSIS COMPLETE in {processing_time:.2f}s\n")
        return jsonify(response), 200

    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}\n")
        import traceback
        traceback.print_exc()
        if file_path and os.path.exists(file_path):
            os.remove(file_path)
        return jsonify({"error": "Analysis failed", "details": str(e)}), 500


@app.route("/clear-cache", methods=["POST"])
def clear_cache():
    a = len(ANALYSIS_CACHE.cache)
    l = len(LLM_CACHE.cache)
    ANALYSIS_CACHE.clear()
    LLM_CACHE.clear()
    return jsonify({"success": True, "cleared_analyses": a, "cleared_llm_responses": l}), 200


if __name__ == "__main__":
    print("\n" + "="*80)
    print("🚀 ATME v7.1 — FIXED THRESHOLD IMPORT")
    print("="*80)
    print(f"   Groq API : {'✅ Ready' if groq_client else '⚠️  NLP-only mode'}")
    print(f"   spaCy    : {'✅ Loaded' if nlp_spacy else '⚠️  Basic mode'}")
    print("\n📡 ENDPOINTS:")
    print("   GET  /health       - System status")
    print("   POST /analyze      - Analyze document")
    print("   POST /clear-cache  - Clear cache")
    print("="*80 + "\n")
    app.run(debug=False, host="0.0.0.0", port=5000, threaded=True)