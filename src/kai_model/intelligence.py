"""Kai Model intelligence layer: 30 layers x 10 capabilities = 300.

Real, small, rule-based helpers (no external API): language/intent/keyword
detection, ambiguity check, unsupported-claim guard, task planning, and an
honest scorecard. Status meaning: built = working code + tests in this repo,
partial = some capabilities work, roadmap = not built yet (e.g. multimodal).
"""
import re
from collections import Counter

HINGLISH = {"kya", "hai", "kaise", "karo", "karna", "mujhe", "mera", "meri",
            "batao", "samjhao", "chahiye", "nahi", "nhi", "aur", "bhi", "ye",
            "wo", "karke", "hoga", "hota", "kyu", "kyun", "kab", "kahan",
            "acha", "achha", "theek", "matlab", "wala", "wali", "dena", "do",
            "sawal", "jawab", "padhai", "exam", "notes", "seekho", "sikhado"}
STOP = set("the a an is are was were be been to of in on for and or what how "
           "why when where which who whom this that it its i you he she we they "
           "me my your our do does did can could should would please tell give "
           "explain define kya hai kaise karo mujhe mera batao aur bhi ye wo".split())
TECH = {"tcp", "udp", "dbms", "sql", "api", "cpu", "gpu", "os", "dsa", "cn",
        "osi", "dns", "dhcp", "http", "https", "python", "java", "c++",
        "javascript", "react", "git", "github", "linux", "ai", "ml", "llm"}


def detect_language(text: str) -> str:
    """Return 'hi' (Devanagari), 'hinglish' (Roman Hindi+English), or 'en'."""
    if re.search(r"[\u0900-\u097F]", text or ""):
        return "hi"
    words = re.findall(r"[a-z']+", (text or "").lower())
    if not words:
        return "en"
    hits = sum(w in HINGLISH for w in words)
    return "hinglish" if hits >= 1 and hits / len(words) >= 0.08 else "en"


_INTENTS = [
    ("scam_check", r"\b(otp|scam|fraud|lottery|kyc|bank account blocked|click.*link|prize jeeta)\b"),
    ("coding", r"\b(code|program|function|debug|bug|error in|leetcode|algorithm likho|python|java|c\+\+|javascript)\b.*\b(code|program|function|likho|write|banao|debug|fix)\b|\b(write|likho|banao)\b.*\b(code|program|function)\b"),
    ("maths", r"(\d\s*[-+*/x×]\s*\d|\d+\s*%|solve|equation|calculate|factorial|prime number|gcd|lcm|average|percentage)"),
    ("compare", r"\b(vs|versus|difference|antar|compare|better)\b"),
    ("plan", r"\b(plan|roadmap|steps|kaise seekhu|how to learn|schedule)\b"),
    ("teach", r"\b(yaad kar lo|remember this|teach|seekh lo)\b"),
    ("explain", r"\b(what is|explain|define|samjhao|kya hai|kya hota|meaning|kaise kaam|how does|how do)\b"),
    ("greeting", r"^\s*(hi|hello|hey|namaste|kaise ho)\b"),
]


def detect_intent(text: str) -> dict:
    t = (text or "").lower()
    for name, pat in _INTENTS:
        if re.search(pat, t):
            return {"intent": name, "confidence": 0.9, "task": name}
    if "?" in t or re.match(r"\s*(what|how|why|when|where|which|who|kya|kaise|kyu)", t):
        return {"intent": "question", "confidence": 0.7, "task": "answer_question"}
    return {"intent": "general", "confidence": 0.5, "task": "respond"}


def keywords(text: str, top: int = 8) -> list:
    words = re.findall(r"[a-z0-9+#.]+", (text or "").lower())
    keep = [w.strip(".") for w in words if (w not in STOP and len(w) > 2) or w in TECH]
    return [w for w, _ in Counter(keep).most_common(top)]


_AMBIGUOUS_WORDS = {"bank": ["river bank", "money bank"],
                    "java": ["programming language", "coffee/island"],
                    "python": ["programming language", "snake"],
                    "apple": ["fruit", "company"], "it": [], "that": [], "this": []}


def check_ambiguity(text: str, context: str = "") -> dict:
    t = (text or "").strip().lower()
    reasons, clarifications = [], []
    if len(t.split()) <= 2:
        reasons.append("prompt too short / incomplete")
    for w, meanings in _AMBIGUOUS_WORDS.items():
        if re.search(rf"\b{w}\b", t):
            if meanings and not any(m.split()[0] in t for m in meanings):
                reasons.append(f"'{w}' has multiple meanings: {', '.join(meanings)}")
                clarifications.append(f"{w} matlab {' ya '.join(meanings)}?")
            elif not meanings and not context:
                reasons.append(f"'{w}' reference without previous context")
    if re.search(r"\b(best|good|better)\b", t) and not re.search(r"\b(for|exam|job|price|speed)\b", t):
        reasons.append("'best/good' without criteria")
    return {"ambiguous": bool(reasons), "reasons": reasons,
            "clarification": clarifications[0] if clarifications else
            ("Thoda detail batao, kis topic par?" if reasons else "")}


def verify_answer(answer: str, evidence: str = "", question: str = "") -> dict:
    """Unsupported-claim guard: flag numbers/absolute claims not in evidence,
    and full-data dumps. Never fabricates; caller should trim or say unknown."""
    issues = []
    ans = answer or ""
    if len(ans.split()) > 220:
        issues.append("answer too long - data dump, trim to what was asked")
    if re.search(r"\b(always|never|100%|guaranteed|definitely|pakka)\b", ans.lower()):
        issues.append("absolute claim - soften unless evidence proves it")
    ev_numbers = set(re.findall(r"\d+(?:\.\d+)?", evidence or ""))
    q_numbers = set(re.findall(r"\d+(?:\.\d+)?", question or ""))
    unsupported = [n for n in re.findall(r"\d+(?:\.\d+)?", ans)
                   if n not in ev_numbers and n not in q_numbers]
    if evidence and unsupported:
        issues.append(f"numbers not in evidence/question: {sorted(set(unsupported))[:5]}")
    if not evidence and re.search(r"\b(source|according to|notes ke hisab)\b", ans.lower()):
        issues.append("claims a source but no evidence given")
    awords = set(keywords(ans, 50))
    ewords = set(keywords(evidence, 200)) if evidence else set()
    ratio = round(len(awords & ewords) / len(awords), 2) if awords and ewords else None
    return {"ok": not issues, "issues": issues, "supported_ratio": ratio}


def plan_task(text: str) -> list:
    intent = detect_intent(text)["intent"]
    base = ["Understand prompt + language + intent",
            "Search memory/notes for relevant knowledge"]
    tail = {"maths": ["Choose formula/algorithm", "Solve step by step", "Verify by substitution"],
            "coding": ["Identify pattern/algorithm", "Write code", "Test with examples", "State complexity"],
            "scam_check": ["Check scam patterns", "Score risk", "Give safe action + 1930/cybercrime.gov.in"],
            "plan": ["Break goal into steps", "Order by dependency", "Give first step"],
            "compare": ["List both sides", "Compare point by point", "Conclusion"]}.get(
            intent, ["Reason from evidence", "Answer only what was asked, short points"])
    return base + tail + ["Verify answer, no unsupported claim"]


def understand_prompt(text: str, context: str = "") -> dict:
    return {"language": detect_language(text), **detect_intent(text),
            "keywords": keywords(text), "ambiguity": check_ambiguity(text, context),
            "plan": plan_task(text)}


# (layer name, status, evidence, [10 capabilities])
LAYERS = [
 ("Prompt understanding","partial","intelligence.understand_prompt",["understand prompt","main question","intent","task","context","keywords","technical terms","natural language","incomplete sentences","ambiguous questions"]),
 ("Language intelligence","partial","detect_language en/hi/hinglish",["detect language","English","Hindi","Hinglish","multilingual","spelling mistakes","grammar misunderstandings","abbreviations","informal language","preserve meaning"]),
 ("Context understanding","partial","space chat history + detail follow-up",["remember context","connect questions","resolve it/that","current topic","separate topics","consistency","context change","avoid repetition","follow-ups","prioritize context"]),
 ("Knowledge retrieval","built","vectordb.py + 6010 note chunks in space",["search dataset","retrieve documents","semantic search","keyword search","rank results","filter irrelevant","multiple sources","track source","detect missing knowledge","avoid unsupported retrieval"]),
 ("Dataset intelligence","partial","MANIFEST.md 48 files reconciled, dedupe",["remove duplicates","corrupted records","validate samples","standardize formats","incorrect labels","contradictions","dataset versions","coverage","knowledge gaps","data quality"]),
 ("Reasoning engine","partial","reasoning.py Soch-Algorithm-Steps-Check",["break into tasks","required information","analyze evidence","compare answers","connect concepts","logical reasoning","contradictions","assumptions","facts vs opinions","evidence conclusions"]),
 ("Answer generation","partial","system prompt short synthesis in space",["answer actual question","clear language","factual consistency","structure long answers","examples","explain technical","avoid irrelevant","match format","adjust length","terminology"]),
 ("Accuracy verification","partial","verify_answer guard + eval",["check claims","verify calculations","logical consistency","compare with evidence","detect hallucinations","unsupported statements","source reliability","outdated info","re-evaluate uncertain","refuse fabrication"]),
 ("Mathematical intelligence","built","maths.py + reasoning.py exact, eval 100/100",["notation","arithmetic","equations","algebra","geometry","percentages","verify results","units","explain solutions","computational tools"]),
 ("Coding intelligence","partial","coding.py patterns incl unseen median",["programming prompts","detect language","generate code","explain code","syntax errors","debug","optimize algorithms","data structures","unit tests","security issues"]),
 ("Technical intelligence","partial","notes: DSA/DBMS/CN/SQL/Java/CCNA/security",["architecture","operating systems","networking","databases","cloud","cybersecurity","APIs","software architecture","technical workflows","facts vs assumptions"]),
 ("Instruction following","partial","SYSTEM_PROMPT.md + editable in space",["explicit instructions","output formats","constraints","prioritize objectives","multi-step tasks","no skipped steps","conflicting instructions","resolve conflicts","clarification","validate output"]),
 ("Ambiguity handling","partial","check_ambiguity",["detect unclear","missing details","multiple interpretations","most likely meaning","avoid assumptions","clarification questions","explain uncertainty","incomplete prompts","contradictory requests","confirm assumptions"]),
 ("Memory intelligence","partial","vectordb + taught.json + chat history",["conversation state","authorized preferences","retrieve memories","avoid irrelevant memory","update outdated","forget requests","separate sessions","protect private info","memory contamination","apply context"]),
 ("Factual intelligence","partial","source-named note answers, honest not-found",["factual questions","opinion questions","facts vs theories","scientific evidence","compare sources","information dates","disputed claims","avoid false certainty","cite sources","correct mistakes"]),
 ("Learning intelligence","partial","teach + retrain + eval compare",["evaluate performance","analyze wrong answers","approved feedback","recurring errors","new training examples","validate new data","controlled retraining","compare versions","prevent regression","monitor improvement"]),
 ("User personalization","partial","Hinglish mirror, short/detail modes",["explanation difficulty","communication style","user expertise","language preference","answer length","topic examples","professional tone","avoid complexity","beginner explanations","expert explanations"]),
 ("Multimodal intelligence","roadmap","no image/audio/video input yet",["image inputs","extract from images","audio inputs","transcribe speech","video inputs","visual analysis","text+images","structured documents","unsupported visual conclusions","multimodal context"]),
 ("Scientific intelligence","partial","general notes only, no research corpus",["scientific terms","principles","experiments","research findings","hypotheses","experimental evidence","correlation vs causation","scientific uncertainty","compare theories","speculation vs fact"]),
 ("Security intelligence","partial","scam.py + injection scan + system prompt",["validate inputs","malicious instructions","prompt injection","protect system prompt","unauthorized disclosure","confidential info","tool permissions","restrict dangerous ops","audit logs","security testing"]),
 ("Tool intelligence","partial","router chooses brain/tool, honest limits",["when tools needed","select tools","validate inputs","authorized calls","tool failures","interpret results","verify external info","avoid unnecessary calls","track status","never claim uncompleted success"]),
 ("Search intelligence","partial","vectordb search; web search in agent, not model",["question to query","search sources","rank results","filter irrelevant","compare sources","publication dates","authoritative sources","extract passages","source attribution","retrieved vs generated"]),
 ("Response quality","partial","short synthesis + verify_answer length guard",["answer directly","logical structure","readability","avoid redundancy","accurate definitions","examples","limitations","avoid misleading","consistent terminology","review quality"]),
 ("Error recovery","partial","honest not-found, retries in ingestion",["detect failures","error causes","retry recoverable","no endless loops","useful errors","preserve intermediate","malformed input","incomplete outputs","validate repairs","report unresolved honestly"]),
 ("Performance intelligence","partial","batched training, sampled space training labelled",["inference speed","reduce computation","context length","memory usage","batch requests","cache results","latency","GPU resources","model loading","reliability"]),
 ("Ethical intelligence","partial","honest limits, privacy, MIT + source respect",["avoid discrimination","biased datasets","privacy","avoid deceptive claims","communicate limitations","intellectual property","sensitive topics","avoid harmful instructions","safety policies","transparency"]),
 ("Planning intelligence","partial","plan_task",["understand objectives","subtasks","dependencies","prioritize steps","resource estimates","track progress","adapt plans","identify blockers","validate steps","actionable results"]),
 ("Advanced intelligence","partial","multi-step reasoning traces 5000",["multi-step reasoning","alternative solutions","trade-offs","abstract patterns","generalize concepts","transfer knowledge","complex relationships","hidden assumptions","competing hypotheses","evidence conclusions"]),
 ("Continuous evaluation","partial","eval.py seeded benchmark 500/500 claimed types",["benchmark datasets","accuracy","precision","recall","F1-score","hallucination rate","unseen prompts","regression testing","adversarial testing","production monitoring"]),
 ("Final answer intelligence","partial","understand->retrieve->reason->verify pipeline",["exact requirement","best knowledge","analyze evidence","relevant answer","factual consistency","instruction compliance","unsupported claims","communicate uncertainty","requested format","measure and improve"]),
]


def scorecard() -> dict:
    layers = [{"layer": i + 1, "name": n, "status": s, "evidence": e,
               "capabilities": c} for i, (n, s, e, c) in enumerate(LAYERS)]
    counts = Counter(s for _, s, _, _ in LAYERS)
    return {"total_layers": len(layers), "total_capabilities":
            sum(len(c) for *_, c in LAYERS), "built": counts["built"],
            "partial": counts["partial"], "roadmap": counts["roadmap"],
            "layers": layers}
