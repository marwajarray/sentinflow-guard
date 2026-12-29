"""
SentinFlow Guard — dashboard_v3.py (Étape 7 : renommage de l'agent + mode vocal)

Nouveautés par rapport à dashboard_v2.py :
  1. L'agent ne s'appelle plus « ai / IA » : le label affiché dans la conversation
     est AGENT_NAME (constante JS en haut du <script>, facile à changer).
     -> une seule ligne à éditer :  const AGENT_NAME = "SENTINEL";
  2. Mode vocal :
       - GET  /api/voices            : liste des voix disponibles
       - POST /api/tts               : synthèse vocale edge-tts (gratuit, avec cache disque)
       - bouton « 🔊 » sur chaque bulle de l'agent + « Réécouter »
       - « 🎤 Dicter » : micro -> texte dans le champ #msg
       - « Voix auto » : chaque nouvelle réponse de l'agent est lue automatiquement
       - fallback navigateur (speechSynthesis) si edge-tts n'est pas installé / hors ligne

Installation :
    pip install -U fastapi uvicorn edge-tts reportlab
    uvicorn dashboard_v3:app --reload
    -> http://127.0.0.1:8000   (Chrome ou Edge pour le micro)
"""

import csv
import datetime
import hashlib
import io
import uuid
from pathlib import Path

from fastapi import Body, FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel

from guard_agent_v5 import agent_app, read_audit, current_thread_id


# ---------------------------------------------------------------------------
# VOIX — configuration
# ---------------------------------------------------------------------------
VOICE_DIR = Path("voice_cache")
VOICE_DIR.mkdir(exist_ok=True)

DEFAULT_VOICE = "fr-FR-HenriNeural"
VOICES = [
    {"id": "fr-FR-HenriNeural", "label": "Henri (homme, posé)"},
    {"id": "fr-FR-DeniseNeural", "label": "Denise (femme, claire)"},
    {"id": "fr-FR-VivienneMultilingualNeural", "label": "Vivienne (multilingue)"},
    {"id": "fr-FR-RemyMultilingualNeural", "label": "Rémy (multilingue)"},
    {"id": "en-US-GuyNeural", "label": "Guy (anglais)"},
]
VOICE_IDS = {v["id"] for v in VOICES}


# ---------------------------------------------------------------------------
# Modèles de requêtes
# ---------------------------------------------------------------------------
class TriageRequest(BaseModel):
    message: str
    thread_id: str = ""


class DecisionRequest(BaseModel):
    thread_id: str
    decision: str  # "APPROVE" ou "REJECT"
    analyst: str = "anonymous"


class TTSRequest(BaseModel):
    text: str
    voice: str = DEFAULT_VOICE


# ---------------------------------------------------------------------------
# Sérialisation de l'état (source de vérité = checkpointer SQLite, plus de RAM)
# ---------------------------------------------------------------------------
def serialize_state(thread_id: str) -> dict:
    config = {"configurable": {"thread_id": thread_id}}
    state = agent_app.get_state(config)
    values = state.values or {}

    interrupts = []
    for task in state.tasks or []:
        for intr in getattr(task, "interrupts", []) or []:
            interrupts.append(intr.value)

    messages = []
    for m in values.get("messages", []) or []:
        if isinstance(m, dict):
            role, content = m.get("role", "assistant"), m.get("content", "")
            tool_calls = m.get("tool_calls") or []
        else:
            role = getattr(m, "type", "assistant")
            content = getattr(m, "content", "")
            tool_calls = getattr(m, "tool_calls", None) or []
        messages.append({
            "role": role,
            "content": content,
            "tool_calls": [
                {"name": tc.get("name"), "args": tc.get("args")}
                for tc in tool_calls if isinstance(tc, dict)
            ],
        })

    paused_at = list(state.next or [])
    blocked = bool(values.get("blocked", False))
    risk_reason = values.get("risk_reason", "PENDING")

    status = "PAUSED_HITL" if paused_at else ("BLOCKED" if blocked else "READY")
    if not messages:
        status = "EMPTY"
    elif not paused_at and not blocked and messages[-1]["role"] in ("ai", "assistant"):
        status = "RESOLVED"

    return {
        "thread_id": thread_id,
        "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "status": status,
        "blocked": blocked,
        "risk_reason": risk_reason,
        "paused_at": paused_at,
        "interrupts": interrupts,
        "messages": messages,
    }


def list_threads() -> list[dict]:
    """Parcourt l'historique des threads persistés dans le checkpointer SQLite."""
    threads = []
    try:
        for state in agent_app.get_state_history(
            {"configurable": {"thread_id": "*"}}, limit=50
        ):
            values = state.values or {}
            if not values.get("messages"):
                continue
            last = values["messages"][-1]
            preview = getattr(last, "content", "") or ""
            if isinstance(preview, list):
                preview = " ".join(str(p) for p in preview)
            threads.append({
                "thread_id": (state.config or {}).get("configurable", {}).get("thread_id", "?"),
                "status": "PAUSED_HITL" if list(state.next or []) else "SAVED",
                "risk_reason": values.get("risk_reason", "PENDING"),
                "preview": preview[:80],
            })
    except Exception:
        pass
    # dédoublonnage par thread_id en gardant le plus récent
    seen, unique = set(), []
    for t in threads:
        if t["thread_id"] not in seen:
            seen.add(t["thread_id"])
            unique.append(t)
    return unique


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
app = FastAPI(title="SentinFlow Guard Console v3")


@app.post("/api/triage")
def run_triage(req: TriageRequest):
    thread_id = (req.thread_id or "").strip() or f"soc-{uuid.uuid4().hex[:8]}"
    current_thread_id.thread_id = thread_id
    config = {"configurable": {"thread_id": thread_id}}
    agent_app.invoke(
        {"messages": [{"role": "user", "content": req.message}]},
        config=config,
    )
    result = serialize_state(thread_id)
    result["threads"] = list_threads()
    return result


@app.post("/api/decision")
def decide(req: DecisionRequest):
    current_thread_id.thread_id = req.thread_id
    config = {"configurable": {"thread_id": req.thread_id}}
    decision = "APPROVE" if req.decision.upper() == "APPROVE" else "REJECT"
    agent_app.invoke(
        Command(resume={"decision": decision, "analyst": req.analyst or "anonymous"}),
        config=config,
    )
    result = serialize_state(req.thread_id)
    result["threads"] = list_threads()
    return result


@app.get("/api/state/{thread_id}")
def get_state(thread_id: str):
    result = serialize_state(thread_id)
    result["threads"] = list_threads()
    return result


@app.get("/api/audit")
def audit_json(limit: int = 100):
    entries = read_audit(limit=limit)
    try:
        total = len(read_audit(limit=100000))
    except Exception:
        total = len(entries)
    return JSONResponse({"entries": entries, "total": total})


@app.get("/api/audit/export")
def audit_export_csv():
    """Export CSV du journal d'audit (pour le rapport PFE / la soutenance)."""
    entries = read_audit(limit=10000)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(entries[0].keys()) if entries else
                            ["audit_id", "thread_id", "ts_utc", "event", "decision", "analyst", "target", "risk_reason"])
    writer.writeheader()
    writer.writerows(entries)
    buffer.seek(0)
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=sentinflow_audit.csv"},
    )


# ---------------------------------------------------------------------------
# VOIX — endpoints
# ---------------------------------------------------------------------------
@app.get("/api/voices")
def api_voices():
    return {"voices": VOICES, "default": DEFAULT_VOICE}


@app.get("/api/tts/diag")
def api_tts_diag():
    """Diagnostic : quels moteurs de voix sont réellement disponibles ?"""
    info = {
        "edge_tts": False, "edge_tts_version": None, "pyttsx3": False,
        "cache": len(list(VOICE_DIR.glob("*.mp3"))) + len(list(VOICE_DIR.glob("*.wav"))),
    }
    try:
        import edge_tts
        info["edge_tts"] = True
        info["edge_tts_version"] = getattr(edge_tts, "__version__", "?")
    except Exception as exc:
        info["edge_tts_error"] = repr(exc)
    try:
        import pyttsx3  # noqa: F401
        info["pyttsx3"] = True
    except Exception as exc:
        info["pyttsx3_error"] = repr(exc)
    return info


def _pyttsx3_to_wav(text: str, voice: str, out_wav: Path) -> None:
    """Secours HORS-LIGNE : voix SAPI5 de Windows (aucun internet requis)."""
    import pyttsx3

    engine = pyttsx3.init()
    wanted = "denise" if "Denise" in voice else ("hortense" if voice.startswith("fr") else "")
    for v in engine.getProperty("voices") or []:
        vid = f"{getattr(v, 'id', '')} {getattr(v, 'name', '')}".lower()
        if wanted and wanted in vid:
            engine.setProperty("voice", v.id)
            break
    engine.setProperty("rate", 178)
    engine.save_to_file(text, str(out_wav))
    engine.runAndWait()


@app.post("/api/tts")
async def api_tts(req: TTSRequest = Body(...)):
    """Synthèse vocale — 3 moteurs en cascade, avec cache disque.

    1. cache disque (.mp3 edge-tts ou .wav pyttsx3) -> réponse instantanée
    2. edge-tts (en ligne, voix neuronales, gratuit)      -> .mp3
    3. pyttsx3 (hors-ligne, voix Windows SAPI5)            -> .wav
    Si tout échoue, on renvoie l'erreur réelle en JSON (jamais un silence).
    """
    text = (req.text or "").strip()
    if not text:
        return JSONResponse({"ok": False, "error": "empty text"}, status_code=400)
    voice = req.voice if req.voice in VOICE_IDS else DEFAULT_VOICE
    key = hashlib.md5((voice + "|" + text).encode("utf-8")).hexdigest()[:16]
    errors = []

    # 1) cache
    for ext, media in ((".mp3", "audio/mpeg"), (".wav", "audio/wav")):
        cached = VOICE_DIR / f"{key}{ext}"
        if cached.exists() and cached.stat().st_size > 500:
            return Response(
                content=cached.read_bytes(), media_type=media,
                headers={"Cache-Control": "no-store", "X-Voice": voice, "X-Engine": ext[1:]},
            )

    # 2) edge-tts (en ligne)
    try:
        import asyncio
        import edge_tts
        mp3 = VOICE_DIR / f"{key}.mp3"
        await asyncio.wait_for(edge_tts.Communicate(text[:900], voice).save(str(mp3)), timeout=45)
        if mp3.exists() and mp3.stat().st_size > 500:
            return Response(
                content=mp3.read_bytes(), media_type="audio/mpeg",
                headers={"Cache-Control": "no-store", "X-Voice": voice, "X-Engine": "edge-tts"},
            )
        errors.append("edge-tts: fichier vide (voix inconnue ?)")
    except Exception as exc:
        errors.append(f"edge-tts: {type(exc).__name__}: {exc}")

    # 3) pyttsx3 (hors-ligne)
    try:
        wav = VOICE_DIR / f"{key}.wav"
        _pyttsx3_to_wav(text[:900], voice, wav)
        if wav.exists() and wav.stat().st_size > 500:
            return Response(
                content=wav.read_bytes(), media_type="audio/wav",
                headers={"Cache-Control": "no-store", "X-Voice": voice, "X-Engine": "pyttsx3"},
            )
        errors.append("pyttsx3: fichier wav vide")
    except Exception as exc:
        errors.append(f"pyttsx3: {type(exc).__name__}: {exc}")

    return JSONResponse({"ok": False, "error": " | ".join(errors)[:600]}, status_code=502)



# ---------------------------------------------------------------------------
# RAPPORT D'INCIDENT (PDF) — bonus : l'agent rédige son rapport tout seul
#   GET /api/report/{thread_id}          -> PDF (reportlab)
#   GET /api/report/{thread_id}?fmt=html -> version HTML imprimable
# ---------------------------------------------------------------------------
def _pdf_safe(text, limit: int = 4000) -> str:
    """Nettoie un texte pour le PDF : retire emojis / caracteres non latin-1,
    echappe le XML (reportlab Paragraph attend du mini-HTML)."""
    kept = []
    for ch in str(text or ""):
        if ch in "\n\t":
            kept.append(ch)
            continue
        try:
            ch.encode("latin-1")
            kept.append(ch)
        except UnicodeEncodeError:
            pass
    out = "".join(kept)[:limit]
    return out.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _agent_label(role) -> str:
    r = str(role or "").lower()
    if r in ("ai", "assistant"):
        return "SENTINEL"
    if r in ("human", "user"):
        return "ANALYSTE"
    if r == "tool":
        return "OUTIL"
    return r.upper() or "?"


def _incident_data(thread_id: str) -> dict:
    st = serialize_state(thread_id)
    audit = []
    try:
        audit = [e for e in (read_audit(limit=5000) or [])
                 if str(e.get("thread_id")) == thread_id]
    except Exception:
        audit = []
    msgs = st.get("messages") or []
    summary = ""
    for m in reversed(msgs):
        if str(m.get("role", "")).lower() in ("ai", "assistant"):
            summary = str(m.get("content") or "")
            break
    decision, analyst = "EN_ATTENTE", ""
    for e in audit:
        if str(e.get("decision") or "").upper() in ("APPROVE", "REJECT"):
            decision = str(e["decision"]).upper()
            analyst = str(e.get("analyst") or "")
    return {"state": st, "audit": audit, "summary": summary,
            "decision": decision, "analyst": analyst, "messages": msgs}


def build_incident_pdf(thread_id: str) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.pdfgen import canvas as _canvas
    from reportlab.platypus import (Paragraph, SimpleDocTemplate, Spacer, Table,
                                    TableStyle)

    d = _incident_data(thread_id)
    st, messages, audit = d["state"], d["messages"], d["audit"]
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1x", parent=ss["Title"], fontSize=17, leading=20,
                        textColor=colors.HexColor("#1a2433"), alignment=0, spaceAfter=2)
    sub = ParagraphStyle("subx", parent=ss["Normal"], fontSize=8.5, leading=11,
                         textColor=colors.HexColor("#64748f"), spaceAfter=10)
    h2 = ParagraphStyle("h2x", parent=ss["Heading2"], fontSize=11.5, leading=14,
                        textColor=colors.HexColor("#2563eb"), spaceBefore=12, spaceAfter=5)
    body = ParagraphStyle("bodyx", parent=ss["Normal"], fontSize=9, leading=12.5,
                          textColor=colors.HexColor("#1a2433"))
    cell = ParagraphStyle("cellx", parent=ss["Normal"], fontSize=8, leading=10.5)
    cellb = ParagraphStyle("cellbx", parent=cell, fontName="Helvetica-Bold")
    GRID = colors.HexColor("#dce4f2")
    HEAD = colors.HexColor("#eff4ff")

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=17 * mm, rightMargin=17 * mm,
                            topMargin=16 * mm, bottomMargin=17 * mm,
                            title="Rapport d'incident " + thread_id,
                            author="SentinFlow Guard")

    def _footer(cv, dc):
        cv.saveState()
        cv.setFont("Helvetica", 7.5)
        cv.setFillColor(colors.HexColor("#64748f"))
        cv.drawString(17 * mm, 10 * mm,
                      "SentinFlow Guard - rapport genere automatiquement - donnees locales")
        cv.drawRightString(193 * mm, 10 * mm, "page %d" % dc.page)
        cv.setStrokeColor(GRID)
        cv.line(17 * mm, 13 * mm, 193 * mm, 13 * mm)
        cv.restoreState()

    story = []
    story.append(Paragraph("SentinFlow Guard - Rapport d'incident", h1))
    story.append(Paragraph(
        "Incident <b>%s</b> &nbsp;|&nbsp; genere le %s &nbsp;|&nbsp; classification : INTERNE"
        % (_pdf_safe(thread_id), now), sub))

    recap = [
        [Paragraph("Champ", cellb), Paragraph("Valeur", cellb)],
        [Paragraph("Thread ID", cell), Paragraph(_pdf_safe(thread_id), cell)],
        [Paragraph("Statut", cell), Paragraph(_pdf_safe(st.get("status")), cell)],
        [Paragraph("Risk reason", cell), Paragraph(_pdf_safe(st.get("risk_reason")), cell)],
        [Paragraph("Decision analyste", cell), Paragraph(_pdf_safe(d["decision"]), cell)],
        [Paragraph("Analyste", cell), Paragraph(_pdf_safe(d["analyst"] or "-"), cell)],
        [Paragraph("Messages du thread", cell), Paragraph(str(len(messages)), cell)],
        [Paragraph("Entrees d'audit liees", cell), Paragraph(str(len(audit)), cell)],
        [Paragraph("Prompt injection detectee", cell),
         Paragraph("OUI (voir journal d'audit)" if any(
             "GUARDRAIL" in str(e.get("event", "")).upper() for e in audit) else "non", cell)],
    ]
    t = Table(recap, colWidths=[45 * mm, 110 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HEAD),
        ("GRID", (0, 0), (-1, -1), 0.4, GRID),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t)

    story.append(Paragraph("1. Resume executif", h2))
    story.append(Paragraph(_pdf_safe(d["summary"], 3000) or "Aucune conclusion de l'agent.", body))

    story.append(Paragraph("2. Chronologie de l'incident", h2))
    if messages:
        rows = [[Paragraph("Role", cellb), Paragraph("Contenu", cellb)]]
        for m in messages:
            rows.append([Paragraph(_agent_label(m.get("role")), cell),
                         Paragraph(_pdf_safe(m.get("content"), 800) or "-", cell)])
        t2 = Table(rows, colWidths=[24 * mm, 131 * mm], repeatRows=1)
        t2.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), HEAD),
            ("GRID", (0, 0), (-1, -1), 0.4, GRID),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(t2)
    else:
        story.append(Paragraph("Aucun message enregistre sur ce thread.", body))

    story.append(Paragraph("3. Journal d'audit (preuve / tracabilite)", h2))
    if audit:
        rows = [[Paragraph(h, cellb) for h in
                 ("Horodatage", "Evenement", "Decision", "Analyste", "Cible")]]
        for e in audit:
            rows.append([
                Paragraph(_pdf_safe(e.get("ts_utc"), 40), cell),
                Paragraph(_pdf_safe(e.get("event"), 40), cell),
                Paragraph(_pdf_safe(e.get("decision"), 20), cell),
                Paragraph(_pdf_safe(e.get("analyst"), 30) or "-", cell),
                Paragraph(_pdf_safe(e.get("target"), 40) or "-", cell),
            ])
        t3 = Table(rows, colWidths=[42 * mm, 40 * mm, 24 * mm, 25 * mm, 24 * mm], repeatRows=1)
        t3.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), HEAD),
            ("GRID", (0, 0), (-1, -1), 0.4, GRID),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(t3)
    else:
        story.append(Paragraph("Aucune entree d'audit liee a ce thread.", body))

    story.append(Paragraph("4. Recommandations", h2))
    for line in [
        "Verifier l'authenticite de l'alerte (source, horodatage, heartbeat) avant toute action.",
        "Confirmer l'IP source sur au moins deux sources de threat intelligence.",
        "Si l'IP est reconnue malveillante : blocage cote pare-feu apres validation humaine (HITL).",
        "Journaliser la decision de l'analyste avec son identite (exigence d'auditabilite).",
        "Si recidive sur la meme IP : escalade et rapport d'incident (ce document).",
    ]:
        story.append(Paragraph("- " + line, body))
        story.append(Spacer(1, 2))

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()


def report_html(thread_id: str) -> str:
    d = _incident_data(thread_id)
    st, messages, audit = d["state"], d["messages"], d["audit"]
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    esc = (lambda x: str(x or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    msg_rows = "".join(
        "<tr><td><b>%s</b></td><td>%s</td></tr>" % (_agent_label(m.get("role")),
                                                   esc(m.get("content"))[:2000])
        for m in messages) or "<tr><td colspan='2'>Aucun message.</td></tr>"
    audit_rows = "".join(
        "<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (
            esc(e.get("ts_utc")), esc(e.get("event")), esc(e.get("decision")),
            esc(e.get("analyst")), esc(e.get("target")))
        for e in audit) or "<tr><td colspan='5'>Aucune entree d'audit.</td></tr>"

    style = (
        "body{font-family:system-ui,sans-serif;color:#1a2433;max-width:880px;margin:24px auto;"
        "padding:0 18px;font-size:13px}h1{font-size:20px;margin:0 0 4px}"
        ".sub{color:#64748f;font-size:11px;margin-bottom:18px}"
        "h2{color:#2563eb;font-size:14px;margin:22px 0 6px}"
        "table{width:100%;border-collapse:collapse;font-size:12px}"
        "th,td{border:1px solid #dce4f2;padding:6px 8px;text-align:left;vertical-align:top}"
        "th{background:#eff4ff;color:#2563eb}"
        "tr:nth-child(even) td{background:#f8fafc}@media print{@page{margin:14mm}}"
    )
    return (
        "<!doctype html><html lang='fr'><head><meta charset='utf-8'/>"
        "<title>Rapport d'incident " + esc(thread_id) + "</title>"
        "<style>" + style + "</style></head><body>"
        "<h1>SentinFlow Guard - Rapport d'incident</h1>"
        "<div class='sub'>Incident <b>" + esc(thread_id) + "</b> | genere le " + now +
        " | Statut " + esc(st.get("status")) + " | Risk " + esc(st.get("risk_reason")) +
        " | Decision " + esc(d["decision"]) + " (" + esc(d["analyst"] or "-") + ")</div>"
        "<h2>1. Resume executif</h2><p>" + esc(d["summary"]) + "</p>"
        "<h2>2. Chronologie</h2><table><thead><tr><th>Role</th><th>Contenu</th></tr></thead>"
        "<tbody>" + msg_rows + "</tbody></table>"
        "<h2>3. Journal d'audit</h2><table><thead><tr><th>Horodatage</th><th>Evenement</th>"
        "<th>Decision</th><th>Analyste</th><th>Cible</th></tr></thead><tbody>" + audit_rows +
        "</tbody></table></body></html>"
    )


@app.get("/api/report/{thread_id}")
def api_report(thread_id: str, fmt: str = "pdf"):
    if fmt.lower() == "html":
        return HTMLResponse(report_html(thread_id))
    try:
        import reportlab  # noqa: F401
    except ImportError:
        return JSONResponse(
            {"ok": False, "error": "reportlab non installe - pip install reportlab"},
            status_code=503)
    try:
        pdf = build_incident_pdf(thread_id)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": "pdf: %s" % exc}, status_code=500)
    return Response(
        content=pdf, media_type="application/pdf",
        headers={"Content-Disposition": 'inline; filename="incident_%s.pdf"' % thread_id},
    )



# ---------------------------------------------------------------------------
# GRAPHE LANGGRAPH — rendu SVG (style "gitdiagram") + nœud actif du thread
#   GET /api/graph.svg?thread_id=...   -> image/svg+xml
# ---------------------------------------------------------------------------
def _graph_topology():
    """(nodes, edges) depuis le graphe LangGraph compile, avec repli statique."""
    nodes, edges = [], []
    try:
        g = agent_app.get_graph()
        raw = g.nodes
        ids = list(raw.keys()) if hasattr(raw, "keys") else [str(getattr(n, "id", n)) for n in raw]
        nodes = [str(i) for i in ids]
        for e in g.edges:
            data = getattr(e, "data", None) or {}
            label = ""
            if isinstance(data, dict):
                label = str(data.get("label") or data.get("condition") or data.get("name") or "")
            edges.append({"source": str(e.source), "target": str(e.target),
                          "label": label, "conditional": bool(getattr(e, "conditional", False))})
    except Exception:
        nodes, edges = [], []
    if len(nodes) < 3:
        nodes = ["__start__", "guardrail", "agent", "tools", "human_review", "__end__"]
        edges = [
            {"source": "__start__", "target": "guardrail", "label": "", "conditional": False},
            {"source": "guardrail", "target": "agent", "label": "ok", "conditional": True},
            {"source": "guardrail", "target": "__end__", "label": "blocked", "conditional": True},
            {"source": "agent", "target": "tools", "label": "tool_call", "conditional": True},
            {"source": "agent", "target": "human_review", "label": "sensitive", "conditional": True},
            {"source": "agent", "target": "__end__", "label": "final", "conditional": True},
            {"source": "tools", "target": "agent", "label": "retour", "conditional": False},
            {"source": "human_review", "target": "tools", "label": "APPROVE", "conditional": True},
            {"source": "human_review", "target": "agent", "label": "REJECT", "conditional": True},
        ]
    seen, uniq = set(), []
    for e in edges:
        k = (e["source"], e["target"], e["label"])
        if k not in seen:
            seen.add(k)
            uniq.append(e)
    return nodes, uniq


def _svg_esc(x):
    return (str(x or "").replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def _node_label(n):
    return {"__start__": "START", "__end__": "END"}.get(n, str(n).replace("_", " ").upper())


def build_graph_svg(thread_id: str = "") -> str:
    from collections import deque

    nodes, edges = _graph_topology()
    paused, blocked, used_tools = [], False, False
    if thread_id:
        try:
            st = serialize_state(thread_id)
            paused = [str(x) for x in (st.get("paused_at") or [])]
            blocked = bool(st.get("blocked"))
            used_tools = any(str(m.get("role", "")).lower() == "tool"
                             for m in (st.get("messages") or []))
        except Exception:
            pass

    # ---- 1. niveaux : BFS depuis START
    level = {}
    if "__start__" in nodes:
        level["__start__"] = 0
        dq = deque(["__start__"])
        while dq:
            cur = dq.popleft()
            for e in edges:
                if e["source"] == cur and e["target"] not in level:
                    level[e["target"]] = level[cur] + 1
                    dq.append(e["target"])
    real = [n for n in nodes if n not in ("__start__", "__end__")]
    if real and not any(n in level for n in real):
        for i, n in enumerate(real):
            level[n] = i + 1
    base = max(level.values()) if level else 0
    for n in real:
        level.setdefault(n, (base or 0) + 1)
    if "__end__" in nodes:
        level["__end__"] = max([level[n] for n in real] or [0]) + 1
    for n in nodes:
        level.setdefault(n, 0)

    # ---- 2. colonnes + barycentre
    cols = {}
    for n in nodes:
        cols.setdefault(level[n], []).append(n)
    row_of = {}
    for lvl in sorted(cols):
        items = cols[lvl]

        def bary(n):
            idx = [row_of[e["source"]] for e in edges
                   if e["target"] == n and e["source"] in row_of]
            return (sum(idx) / len(idx)) if idx else 1e9

        items.sort(key=lambda n: (bary(n), str(n)))
        for i, n in enumerate(items):
            row_of[n] = i
        cols[lvl] = items

    skip = [e for e in edges
            if level.get(e["target"], 0) - level.get(e["source"], 0) > 1]
    back = [e for e in edges if e["target"] != e["source"]
            and level.get(e["target"], 0) <= level.get(e["source"], 0)]

    BW, BH, CX, RY, MX = 156, 52, 250, 88, 28
    Y0 = 26 + 24 * max(1, len(skip))
    maxrow = max(len(v) for v in cols.values())
    bottom = Y0 + (maxrow - 1) * RY + BH
    W = MX * 2 + max(cols) * CX + BW
    H = bottom + 42 + 22 * max(1, len(back)) + 26

    pos = {}
    for lvl, items in cols.items():
        for i, n in enumerate(items):
            pos[n] = (MX + lvl * CX, Y0 + i * RY)

    out_idx, out_cnt = {}, {}
    for n in nodes:
        outs = [e for e in edges if e["source"] == n]
        out_cnt[n] = len(outs)
        for j, e in enumerate(outs):
            out_idx[id(e)] = j

    def style_of(n):
        low = str(n).lower()
        if n in ("__start__", "__end__"):
            return "#111b29", "#34506c", "#8fa6bd"
        if "guard" in low:
            return ("#2a1014", "#ef4444", "#fca5a5") if blocked else ("#0b2a1d", "#22c55e", "#86efac")
        if "human" in low or "review" in low or "approv" in low or "hitl" in low:
            return "#2b1d07", "#f59e0b", "#fcd34d"
        if "tool" in low:
            return ("#0e1a34", "#6366f1", "#c7d2fe") if not used_tools else ("#152253", "#818cf8", "#e0e7ff")
        if "agent" in low or "llm" in low or "triage" in low:
            return "#1b1637", "#8b5cf6", "#ddd6fe"
        return "#101a29", "#3a5169", "#c7d7ec"

    def sub_of(n):
        low = str(n).lower()
        if "guard" in low:
            return "Pré-filtre"
        if "agent" in low or "llm" in low or "triage" in low:
            return "SOC Triage LLM"
        if "tool" in low:
            return "Réputation · Historique"
        if "human" in low or "review" in low or "approv" in low or "hitl" in low:
            return "Validation humaine"
        return ""

    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" width="%d" height="%d" '
           'font-family="Inter,Segoe UI,Arial,sans-serif">' % (W, H, W, H)]
    out.append("<defs>")
    for cid, col in (("ah", "#4d6480"), ("ahc", "#8b5cf6"), ("ahb", "#3d5775")):
        out.append('<marker id="%s" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
                   'markerHeight="7" orient="auto-start-reverse">'
                   '<path d="M 0 0 L 10 5 L 0 10 z" fill="%s"/></marker>' % (cid, col))
    out.append("</defs>")

    skip_i = 0
    back_i = 0
    out.append('<g fill="none" stroke-linecap="round">')
    for e in edges:
        src, tgt = e["source"], e["target"]
        if src not in pos or tgt not in pos:
            continue
        sx, sy = pos[src]
        tx, ty = pos[tgt]
        dl = level.get(tgt, 0) - level.get(src, 0)
        col = "#8b5cf6" if e["conditional"] else "#4d6480"
        mk = "ahc" if e["conditional"] else "ah"
        dash = ""
        lab = (e["label"] or "")[:14]
        if dl > 1:
            apex = Y0 - 14 - 22 * (skip_i % 4)
            skip_i += 1
            x1, y1 = sx + BW / 2, sy
            x2, y2 = tx + BW / 2, ty
            d = "M %d %d C %d %d %d %d %d %d" % (x1, y1, x1, apex, x2, apex, x2, y2)
            mid = ((x1 + x2) / 2, apex + 2)
            col, mk, dash = "#3d5775", "ahb", ' stroke-dasharray="6 4"'
        elif dl <= 0 and src != tgt:
            by = bottom + 26 + 22 * back_i
            back_i += 1
            x1, y1 = sx + BW / 2, sy + BH
            x2, y2 = tx + BW / 2, ty + BH
            d = "M %d %d C %d %d %d %d %d %d" % (x1, y1, x1, by, x2, by, x2, y2)
            mid = ((x1 + x2) / 2, by - 9)
            col, mk, dash = "#3d5775", "ahb", ' stroke-dasharray="6 4"'
        else:
            k, n_out = out_idx.get(id(e), 0), max(1, out_cnt.get(src, 1))
            off = (k - (n_out - 1) / 2) * 16
            x1, y1 = sx + BW, sy + BH / 2 + off
            x2, y2 = tx, ty + BH / 2 + off * 0.5
            mxp = (x1 + x2) / 2
            d = "M %d %d C %d %d %d %d %d %d" % (x1, y1, mxp, y1, mxp, y2, x2, y2)
            mid = (mxp, (y1 + y2) / 2)
        out.append('<path d="%s" stroke="%s" stroke-width="1.6"%s marker-end="url(#%s)"/>'
                   % (d, col, dash, mk))
        if lab:
            lw = 5.6 * len(lab) + 16
            out.append('<rect x="%.0f" y="%.0f" width="%.0f" height="18" rx="9" fill="#0a1220" '
                       'stroke="%s" stroke-width="0.9"/>' % (mid[0] - lw / 2, mid[1] - 9, lw, col))
            out.append('<text x="%.0f" y="%.0f" font-size="9.5" fill="%s" text-anchor="middle">%s'
                       '</text>' % (mid[0], mid[1] + 3.5, col, _svg_esc(lab)))
    out.append("</g>")

    for n in nodes:
        if n not in pos:
            continue
        x, y = pos[n]
        fill, stroke, accent = style_of(n)
        is_paused = n in paused
        if is_paused:
            fill, stroke, accent = "#2b1d07", "#f59e0b", "#fcd34d"
        glow = "#f59e0b" if is_paused else stroke
        out.append("<g>")
        out.append('<rect x="%.0f" y="%.0f" width="%d" height="%d" rx="13" fill="%s" '
                   'opacity="0.22" stroke="none"/>'
                   % (x - 3, y - 3, BW + 6, BH + 6, glow))
        out.append('<rect x="%.0f" y="%.0f" width="%d" height="%d" rx="12" fill="%s" stroke="%s" '
                   'stroke-width="%s"/>' % (x, y, BW, BH, fill, stroke,
                                            "2.2" if is_paused else "1.5"))
        out.append('<text x="%.0f" y="%.0f" font-size="12.5" font-weight="800" fill="%s" '
                   'text-anchor="middle" letter-spacing="0.4">%s</text>'
                   % (x + BW / 2, y + BH / 2 - 1, accent, _svg_esc(_node_label(n))))
        sub = sub_of(n)
        if sub:
            out.append('<text x="%.0f" y="%.0f" font-size="8.6" fill="#8fa3bc" '
                       'text-anchor="middle">%s</text>'
                       % (x + BW / 2, y + BH / 2 + 13, _svg_esc(sub)))
        if is_paused:
            out.append('<rect x="%.0f" y="%.0f" width="96" height="18" rx="9" fill="#f59e0b"/>'
                       % (x + BW / 2 - 48, y - 12))
            out.append('<text x="%.0f" y="%.0f" font-size="8.6" font-weight="800" fill="#1a1205" '
                       'text-anchor="middle">EN PAUSE HITL</text>' % (x + BW / 2, y + 0.5))
        out.append("</g>")

    ly = H - 16
    lx = MX
    for lab, colr, dash in (("Conditionnel", "#8b5cf6", ""), ("Retour / arc", "#3d5775", "6 4"),
                            ("Nœud actif (HITL)", "#f59e0b", "")):
        out.append('<line x1="%.0f" y1="%.0f" x2="%.0f" y2="%.0f" stroke="%s" stroke-width="2" %s/>'
                   % (lx, ly, lx + 24, ly, colr, ('stroke-dasharray="%s"' % dash) if dash else ""))
        out.append('<text x="%.0f" y="%.0f" font-size="9.5" fill="#7d92ad">%s</text>'
                   % (lx + 30, ly + 3.5, lab))
        lx += 30 + 5.9 * len(lab) + 22
    out.append('<text x="%d" y="%.0f" font-size="9.5" fill="#4c6480" text-anchor="end">'
               '%d nœuds · %d arêtes · LangGraph</text>' % (W - MX, ly + 3.5, len(nodes), len(edges)))
    out.append("</svg>")
    return "".join(out)


@app.get("/api/graph.svg")
def api_graph_svg(thread_id: str = ""):
    return Response(content=build_graph_svg(thread_id), media_type="image/svg+xml",
                    headers={"Cache-Control": "no-store"})


# ---------------------------------------------------------------------------
# Console web — thème clair (fond blanc + accents bleus)
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def index():
    return r"""<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>SentinFlow Guard — SOC Console</title>
  <style>
    :root{
      --text:#e8effb; --muted:#7d92ad; --dim:#5b7088;
      --line:rgba(94,124,166,.20); --line2:rgba(94,124,166,.34);
      --green:#22c55e; --amber:#f59e0b; --violet:#8b5cf6; --indigo:#6366f1;
      --blue:#38bdf8; --red:#ef4444;
    }
    *{box-sizing:border-box}
    body{margin:0;padding:22px;min-height:100vh;color:var(--text);
      font-family:Inter,system-ui,-apple-system,"Segoe UI",sans-serif;background-attachment:fixed;
      background:
        radial-gradient(1000px 560px at 10% -10%, rgba(34,197,94,.10), transparent 60%),
        radial-gradient(900px 520px at 95% 0%, rgba(99,102,241,.14), transparent 62%),
        radial-gradient(700px 520px at 50% 115%, rgba(139,92,246,.10), transparent 60%),
        linear-gradient(180deg,#080d16 0%,#060a11 100%)}
    .wrap{max-width:1180px;margin:0 auto;display:flex;flex-direction:column;gap:16px}
    .panel{border:1px solid var(--line);border-radius:16px;padding:16px 18px;position:relative;
      background:linear-gradient(180deg,rgba(18,28,44,.86),rgba(11,18,29,.88));
      box-shadow:0 22px 45px -28px rgba(0,0,0,.95), inset 0 1px 0 rgba(255,255,255,.04);
      backdrop-filter:blur(9px)}
    .panel>h2{font-size:12.5px;letter-spacing:1.1px;text-transform:uppercase;font-weight:700;
      color:#b7c9e0;margin:0 0 14px}
    .hdr{display:flex;gap:16px;align-items:center;flex-wrap:wrap}
    .logo{width:56px;height:56px;border-radius:15px;display:grid;place-items:center;font-size:27px;
      background:linear-gradient(145deg,rgba(34,197,94,.22),rgba(99,102,241,.26));
      border:1px solid rgba(120,180,220,.34);box-shadow:0 0 28px rgba(34,197,94,.18)}
    h1{font-size:26px;margin:0;letter-spacing:.2px;font-weight:800}
    h1 small{display:block;font-size:12.5px;font-weight:500;color:var(--muted);margin-top:6px;
      letter-spacing:.1px}
    .chips{display:flex;gap:10px;flex-wrap:wrap;margin-top:14px}
    .chip{display:inline-flex;align-items:center;gap:8px;padding:7px 14px;border-radius:999px;
      font-size:11px;font-weight:700;letter-spacing:.5px;text-transform:uppercase;
      border:1px solid var(--line2);background:rgba(255,255,255,.03);color:#b9cbe2}
    .chip i{width:7px;height:7px;border-radius:50%;background:currentColor;box-shadow:0 0 10px currentColor}
    .chip.g{color:#4ade80;border-color:rgba(34,197,94,.42);background:rgba(34,197,94,.10)}
    .chip.a{color:#fbbf24;border-color:rgba(245,158,11,.42);background:rgba(245,158,11,.10)}
    .chip.b{color:#7dd3fc;border-color:rgba(56,189,248,.42);background:rgba(56,189,248,.10)}
    .chip.v{color:#c4b5fd;border-color:rgba(139,92,246,.42);background:rgba(139,92,246,.10)}
    .chip.r{color:#fca5a5;border-color:rgba(239,68,68,.45);background:rgba(239,68,68,.12)}
    .grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px;align-items:start}
    .col{display:flex;flex-direction:column;gap:16px;min-width:0}
    @media (max-width:980px){.grid2{grid-template-columns:1fr}}
    textarea,input,select{width:100%;background:rgba(255,255,255,.04);border:1px solid var(--line2);
      border-radius:9px;padding:10px 12px;color:var(--text);font-size:13px;font-family:inherit;outline:none}
    select{width:auto}
    textarea::placeholder,input::placeholder{color:#566b85}
    textarea:focus,input:focus,select:focus{border-color:#8b5cf6;box-shadow:0 0 0 3px rgba(139,92,246,.18)}
    .btn{border:1px solid transparent;border-radius:9px;padding:10px 16px;font-weight:700;cursor:pointer;
      font-size:13px;color:#fff;background:linear-gradient(180deg,#3b82f6,#2563eb);
      box-shadow:0 8px 20px -12px rgba(37,99,235,.9)}
    .btn:hover{filter:brightness(1.1)}
    .btn.ghost{background:rgba(255,255,255,.04);border-color:var(--line2);color:#cfe0f7;box-shadow:none}
    .btn.approve{background:linear-gradient(180deg,#22c55e,#15803d);box-shadow:0 8px 20px -12px rgba(34,197,94,.9)}
    .btn.reject{background:linear-gradient(180deg,#ef4444,#b91c1c);box-shadow:0 8px 20px -12px rgba(239,68,68,.9)}
    .btn:disabled{opacity:.45;cursor:not-allowed}
    .row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
    a{color:#7dd3fc;font-size:13px;text-decoration:none}
    a:hover{text-decoration:underline}
    pre{margin:0;background:rgba(0,0,0,.28);border:1px solid var(--line);border-radius:10px;padding:12px;
      font-size:11.5px;overflow:auto;max-height:300px;white-space:pre-wrap;color:#b9cbe2;
      font-family:ui-monospace,Consolas,monospace}
    .msg{border:1px solid var(--line);border-left:3px solid var(--violet);background:rgba(255,255,255,.025);
      padding:9px 12px;font-size:13px;border-radius:0 10px 10px 0;position:relative;line-height:1.5}
    .msg.user{border-left-color:var(--amber)}
    .msg.tool{border-left-color:var(--indigo);background:rgba(99,102,241,.07)}
    .msg.speaking{box-shadow:0 0 0 2px rgba(139,92,246,.45)}
    .msg .say{position:absolute;top:6px;right:8px;border:1px solid var(--line2);background:rgba(255,255,255,.05);
      color:#cfe0f7;border-radius:7px;font-size:11px;padding:2px 7px;cursor:pointer;opacity:.6}
    .msg:hover .say{opacity:1}
    .tag{font-size:10px;padding:2px 9px;border-radius:999px;font-weight:800;text-transform:uppercase;
      letter-spacing:.5px;margin-right:8px;background:rgba(139,92,246,.16);color:#c4b5fd}
    .msg.user .tag{background:rgba(245,158,11,.16);color:#fcd34d}
    .msg.tool .tag{background:rgba(99,102,241,.20);color:#c7d2fe}
    .badge{font-size:11px;padding:2px 9px;border-radius:999px;font-weight:800;letter-spacing:.4px}
    .badge.ok{background:rgba(34,197,94,.16);color:#4ade80;border:1px solid rgba(34,197,94,.4)}
    .badge.err{background:rgba(239,68,68,.16);color:#fca5a5;border:1px solid rgba(239,68,68,.45)}
    .badge.warn{background:rgba(245,158,11,.16);color:#fbbf24;border:1px solid rgba(245,158,11,.45)}
    table{width:100%;border-collapse:collapse;font-size:11.5px}
    th,td{text-align:left;padding:8px;border-bottom:1px solid rgba(94,124,166,.14)}
    th{color:#8fa3bc;text-transform:uppercase;font-size:10px;letter-spacing:.6px;font-weight:700}
    tbody tr:hover td{background:rgba(255,255,255,.02)}
    #graphBox{overflow:auto;border:1px solid var(--line);border-radius:12px;background:rgba(4,9,17,.55);
      padding:6px}
    .hitl{border-color:rgba(245,158,11,.34);box-shadow:0 0 0 1px rgba(245,158,11,.10),
      0 22px 45px -28px rgba(0,0,0,.95)}
    .hitl pre{background:rgba(245,158,11,.07);border-color:rgba(245,158,11,.24);color:#fcd34d}
    .hint{font-size:11.5px;color:var(--dim)}
    .voice-live{animation:pulse 1s infinite}
    @keyframes pulse{0%,100%{opacity:1}50%{opacity:.45}}
    details summary{cursor:pointer;font-size:11.5px;color:var(--muted);margin-bottom:8px}
  </style>
</head>
<body>
<div class="wrap">

  <section class="panel">
    <div class="hdr">
      <div class="logo">🛡️</div>
      <div style="flex:1;min-width:260px">
        <h1>SentinFlow Guard
          <small>AI-Driven SOC Triage &amp; Human-in-the-Loop Guardrail Agent · LangGraph · Ollama (local)</small>
        </h1>
      </div>
    </div>
    <div class="chips">
      <span class="chip g" id="cGuard"><i></i>GUARDRAIL · <span id="kGuard">ACTIVE</span></span>
      <span class="chip a" id="cState"><i></i>STATE · <span id="kStatus">—</span></span>
      <span class="chip b"><i></i>AUDIT PERSISTENCE · SQLite · <span id="kAudit">—</span></span>
      <span class="chip v"><i></i>LLM · Ollama local</span>
      <span class="chip" id="cRisk"><i></i>RISK · <span id="kRisk">—</span></span>
    </div>
  </section>

  <section class="panel">
    <h2>Nouveau triage</h2>
    <div style="display:flex;flex-direction:column;gap:10px">
      <input id="tid" placeholder="thread_id (vide = auto, ex: soc-a1b2c3d4)"/>
      <textarea id="msg" rows="3" placeholder="Ex: 5 failed SSH logins from 10.0.0.8"></textarea>
      <div class="row">
        <button class="btn" id="btnTriage" onclick="triage()">Lancer le triage</button>
        <button class="btn ghost" onclick="refreshState()">Rafraîchir l'état</button>
        <button class="btn ghost" onclick="reportPdf()">📄 Rapport PDF</button>
        <a href="/api/audit/export">⬇ Export audit CSV</a>
      </div>
      <div class="row" style="border-top:1px solid var(--line);padding-top:12px">
        <button class="btn ghost" id="micBtn" onclick="toggleMic()">🎤 Dicter</button>
        <button class="btn ghost" onclick="speakLast()">🔊 Réécouter</button>
        <button class="btn ghost" onclick="stopVoice()">⏹ Stop</button>
        <select id="voiceSel" onchange="saveVoice()"></select>
        <label style="display:flex;align-items:center;gap:6px;font-size:12.5px;color:var(--muted)">
          <input type="checkbox" id="autoVoice" style="width:auto"/> Voix auto
        </label>
        <span class="tag" id="voiceState">voix : prête</span>
        <button class="btn ghost" onclick="voiceDiag()">🩺 Diagnostic voix</button>
      </div>
      <pre id="voiceDiagBox" style="display:none"></pre>
    </div>
  </section>

  <section class="panel">
    <h2>LangGraph agent workflow — compiled topology</h2>
    <div class="row" style="margin-bottom:12px">
      <button class="btn ghost" onclick="loadGraph()">🔄 Rafraîchir le graphe</button>
      <span class="tag" id="graphInfo">nœud actif surligné selon le thread</span>
    </div>
    <div id="graphBox"></div>
  </section>

  <div class="grid2">
    <div class="col">

      <section class="panel hitl" id="hitlCard" style="display:none">
        <h2>Human-in-the-loop (HITL) validation console</h2>
        <pre id="hitlPayload"></pre>
        <div class="row" style="margin-top:12px">
          <input id="analyst" placeholder="Analyste (nom)" style="flex:1;min-width:180px"/>
          <button class="btn approve" onclick="decide('APPROVE')">✔ APPROVE</button>
          <button class="btn reject" onclick="decide('REJECT')">✘ REJECT</button>
        </div>
        <div class="hint" style="margin-top:10px" id="hitlStatus">
          Statut : en attente de signature de l'analyste · action suspendue dans l'état LangGraph
        </div>
      </section>

      <section class="panel">
        <h2>Conversation du thread</h2>
        <div id="msgs" style="display:flex;flex-direction:column;gap:8px"></div>
        <details style="margin-top:12px"><summary>État brut (JSON)</summary>
          <pre id="rawState"></pre></details>
      </section>

    </div>
    <div class="col">
      <section class="panel">
        <h2>Persistent audit trail (SQLite / audit log)</h2>
        <table><thead><tr><th>Horodatage</th><th>Événement</th><th>Décision</th>
          <th>Analyste</th><th>Cible</th><th>Audit ID</th></tr></thead>
          <tbody id="auditBody"></tbody></table>
      </section>
    </div>
  </div>
</div>

<script>
/* =====================================================================
   1. NOM DE L'AGENT
   ===================================================================== */
const AGENT_NAME = "SENTINEL";

const $ = id => document.getElementById(id);
function esc(s){return String(s||'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}

function roleLabel(role){
  const r = String(role||'').toLowerCase();
  if(r === 'ai' || r === 'assistant') return AGENT_NAME;
  if(r === 'human' || r === 'user')   return 'ANALYSTE';
  if(r === 'tool')                    return 'OUTIL';
  if(r === 'system')                  return 'SYSTÈME';
  return (role||'?').toString().toUpperCase();
}
function roleClass(role){
  const r = String(role||'').toLowerCase();
  if(r === 'human' || r === 'user') return 'user';
  if(r === 'tool') return 'tool';
  return '';
}
function isAgentRole(role){
  const r = String(role||'').toLowerCase();
  return r === 'ai' || r === 'assistant';
}
function badge(status){
  if(status==='PAUSED_HITL') return '<span class="badge warn">PAUSED_HITL</span>';
  if(status==='BLOCKED') return '<span class="badge err">BLOCKED</span>';
  if(status==='RESOLVED') return '<span class="badge ok">RESOLVED</span>';
  return '<span class="badge ok">'+esc(status||'—')+'</span>';
}
function setBusy(b){ $('btnTriage').disabled=b; }

let LAST_STATE = null;
function render(data){
  LAST_STATE = data;
  const st = String(data.status||'');

  $('kStatus').innerHTML = badge(data.status);
  $('kRisk').textContent = data.risk_reason || '—';

  const blocked = st === 'BLOCKED';
  $('kGuard').textContent = blocked ? 'BLOCKED' : 'ACTIVE';
  $('cGuard').classList.toggle('r', blocked);
  $('cGuard').classList.toggle('g', !blocked);

  const cState = $('cState');
  cState.classList.toggle('a', st === 'PAUSED_HITL');
  cState.classList.toggle('g', st === 'RESOLVED');
  cState.classList.toggle('r', blocked);
  const cRisk = $('cRisk');
  cRisk.classList.toggle('r', /HIGH|TOR|MALIC|CRIT/i.test(String(data.risk_reason||'')));
  cRisk.classList.toggle('g', /CLEAN|LOW|SAFE/i.test(String(data.risk_reason||'')));

  $('tid').value = data.thread_id || $('tid').value;
  const hitl = $('hitlCard');
  if (data.interrupts && data.interrupts.length){
    hitl.style.display='flex';
    $('hitlPayload').textContent = JSON.stringify(data.interrupts, null, 2);
  } else hitl.style.display='none';

  $('msgs').innerHTML = (data.messages||[]).map(function(m, i){
    const say = isAgentRole(m.role)
      ? `<button class="say" title="Écouter" onclick="speakIndex(${i})">🔊</button>` : '';
    return `<div class="msg ${roleClass(m.role)}" id="msg-${i}">${say}`
      + `<span class="tag">${esc(roleLabel(m.role))}</span>${esc(m.content)}</div>`;
  }).join('') || '<div class="hint">Aucun message sur ce thread.</div>';

  $('rawState').textContent = JSON.stringify({thread_id:data.thread_id, blocked:data.blocked,
    risk_reason:data.risk_reason, paused_at:data.paused_at}, null, 2);
  loadAudit();
  autoVoiceMaybe();
  loadGraph();
}

async function triage(){
  setBusy(true);
  try{
    const res = await fetch('/api/triage', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({message: $('msg').value, thread_id: $('tid').value})});
    render(await res.json());
  } finally { setBusy(false); }
}
async function decide(d){
  setBusy(true);
  try{
    const res = await fetch('/api/decision', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({thread_id: $('tid').value, decision: d, analyst: $('analyst').value || 'anonymous'})});
    render(await res.json());
  } finally { setBusy(false); }
}
function reportPdf(){
  const id = ($('tid').value || '').trim();
  if(!id){ setVoiceState("rapport : lance un triage d'abord"); return; }
  window.open('/api/report/' + encodeURIComponent(id), '_blank');
}
function loadGraph(){
  const box = $('graphBox');
  if(!box) return;
  const id = ($('tid').value || '').trim();
  const src = '/api/graph.svg?thread_id=' + encodeURIComponent(id) + '&t=' + Date.now();
  box.innerHTML = '<img alt="Graphe LangGraph" src="' + src +
    '" style="width:100%;height:auto;min-width:620px;display:block"/>';
}
async function refreshState(){
  const id = $('tid').value.trim();
  if(!id) return;
  const res = await fetch('/api/state/' + encodeURIComponent(id));
  render(await res.json());
}
async function loadAudit(){
  try{
    const res = await fetch('/api/audit?limit=20');
    const data = await res.json();
    const n = (data.entries||[]).length;
    const total = (data.total === undefined) ? n : data.total;
    $('kAudit').textContent = total + ' / ' + n;
    $('auditBody').innerHTML = (data.entries||[]).map(e => {
      const dec = e.decision==='APPROVE' ? '<span class="badge ok">APPROVED</span>'
        : (e.decision==='BLOCKED'||e.decision==='REJECT') ? '<span class="badge err">'+esc(e.decision)+'</span>'
        : e.decision ? '<span class="badge warn">'+esc(e.decision)+'</span>' : '';
      return `<tr><td>${esc(e.ts_utc)}</td><td>${esc(e.event)}</td><td>${dec}</td>
        <td>${esc(e.analyst||'-')}</td><td>${esc(e.target||'-')}</td><td>${esc(e.audit_id)}</td></tr>`;
    }).join('') || '<tr><td colspan="6" class="hint">Aucune entrée pour le moment.</td></tr>';
  }catch(e){}
}

/* =====================================================================
   2. MODE VOCAL
   ===================================================================== */
let audioEl = null, rec = null, listening = false, _lastSpoken = "", _lastCount = 0, _speakingIdx = -1;

function setVoiceState(s, live){
  const e = $('voiceState');
  if(!e) return;
  e.textContent = s;
  e.classList.toggle('voice-live', !!live);
}
async function initVoices(){
  try{
    const r = await fetch('/api/voices');
    const d = await r.json();
    const sel = $('voiceSel');
    sel.innerHTML = (d.voices||[]).map(v =>
      `<option value="${esc(v.id)}">${esc(v.label)}</option>`).join('');
    const saved = localStorage.getItem('sf_voice');
    sel.value = (saved && (d.voices||[]).some(v => v.id === saved)) ? saved : d.default;
  }catch(e){ setVoiceState('voix : indisponible'); }
}
function currentVoice(){ const s = $('voiceSel'); return (s && s.value) || ''; }
function saveVoice(){
  try{ localStorage.setItem('sf_voice', currentVoice()); }catch(e){}
  setVoiceState('voix : ' + currentVoice().split('-').slice(0,2).join('-'));
}
function cleanForSpeech(t){
  return String(t||'').replace(/```[\s\S]*?```/g,' ').replace(/[`*_#>]/g,' ')
                       .replace(/\s+/g,' ').trim();
}
async function speakText(text){
  const t = cleanForSpeech(text);
  if(!t) return;
  stopVoice();
  setVoiceState('🔊 lecture…', true);
  try{
    const r = await fetch('/api/tts', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({text: t.slice(0, 900), voice: currentVoice()})
    });
    if(!r.ok){
      const detail = await r.text();
      console.warn('[SentinFlow TTS]', r.status, detail);
      throw new Error('TTS ' + r.status + ' → ' + detail.slice(0, 200));
    }
    const blob = await r.blob();
    audioEl = new Audio(URL.createObjectURL(blob));
    audioEl.onended = () => { setVoiceState('voix : prête'); clearSpeaking(); audioEl = null; };
    await audioEl.play();
    return;
  }catch(e){
    console.warn('[SentinFlow TTS] echec serveur :', e && e.message);
    setVoiceState('voix : navigateur (secours)', true);
  }
  if(!window.speechSynthesis){ setVoiceState('voix : indisponible'); return; }
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(t);
  u.lang = 'fr-FR'; u.rate = 1.02;
  u.onend = () => { setVoiceState('voix : prête'); clearSpeaking(); };
  speechSynthesis.speak(u);
}
function clearSpeaking(){
  if(_speakingIdx >= 0){
    const el = $('msg-' + _speakingIdx);
    if(el) el.classList.remove('speaking');
    _speakingIdx = -1;
  }
}
function stopVoice(){
  if(audioEl){ try{ audioEl.pause(); }catch(e){} audioEl = null; }
  if(window.speechSynthesis) speechSynthesis.cancel();
  clearSpeaking();
  setVoiceState('voix : prête');
}
async function speakIndex(i){
  if(!LAST_STATE || !LAST_STATE.messages) return;
  const m = LAST_STATE.messages[i];
  if(!m) return;
  clearSpeaking();
  _speakingIdx = i;
  const el = $('msg-' + i);
  if(el) el.classList.add('speaking');
  await speakText(m.content);
}
async function speakLast(){
  const msgs = (LAST_STATE && LAST_STATE.messages) || [];
  for(let i = msgs.length-1; i >= 0; i--){
    if(isAgentRole(msgs[i].role)){ return speakIndex(i); }
  }
  setVoiceState('voix : rien à lire');
}
function autoVoiceMaybe(){
  const box = $('autoVoice');
  if(!box || !box.checked || listening) return;
  const msgs = (LAST_STATE && LAST_STATE.messages) || [];
  if(msgs.length <= _lastCount){ _lastCount = msgs.length; return; }
  _lastCount = msgs.length;
  for(let i = msgs.length-1; i >= 0; i--){
    if(isAgentRole(msgs[i].role)){
      const txt = cleanForSpeech(msgs[i].content);
      if(txt && txt !== _lastSpoken){ _lastSpoken = txt; speakIndex(i); }
      break;
    }
  }
}
function toggleMic(){
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if(!SR){ setVoiceState('micro : utilisez Chrome ou Edge'); return; }
  if(listening){ try{ rec && rec.stop(); }catch(e){} return; }
  const ta = $('msg');
  const base = ta ? (ta.value || '') : '';
  rec = new SR();
  rec.lang = 'fr-FR'; rec.interimResults = true; rec.continuous = false;
  rec.onstart = () => { listening = true; setVoiceState('🎤 écoute…', true);
                        const b = $('micBtn'); if(b) b.textContent = '⏹ Stop'; };
  rec.onresult = (ev) => {
    let txt = '';
    for(let i = ev.resultIndex; i < ev.results.length; i++) txt += ev.results[i][0].transcript;
    if(ta) ta.value = (base ? base + ' ' : '') + txt;
  };
  rec.onerror = (ev) => setVoiceState('micro : ' + ev.error);
  rec.onend = () => { listening = false; setVoiceState('voix : prête');
                      const b = $('micBtn'); if(b) b.textContent = '🎤 Dicter'; };
  rec.start();
}
async function voiceDiag(){
  const box = $('voiceDiagBox');
  box.style.display = 'block';
  box.textContent = 'diagnostic…';
  try{
    const info = await (await fetch('/api/tts/diag')).json();
    const probe = await fetch('/api/tts', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({text:'Test vocal SentinFlow.', voice: currentVoice()})});
    let detail = '';
    if(!probe.ok) detail = await probe.text();
    box.textContent = JSON.stringify(info, null, 2)
      + '\n\ntest /api/tts -> HTTP ' + probe.status
      + (detail ? '\n' + detail : '\nengine: ' + (probe.headers.get('X-Engine') || '?'));
  }catch(e){ box.textContent = 'diagnostic impossible : ' + e; }
}

document.addEventListener('keydown', (e) => {
  if((e.ctrlKey || e.metaKey) && e.key === 'Enter'){ triage(); }
});

window.addEventListener('DOMContentLoaded', () => {
  initVoices();
  loadGraph();
  loadAudit();
  try{ $('autoVoice').checked = localStorage.getItem('sf_autovoice') === '1'; }catch(e){}
  $('autoVoice').addEventListener('change', () => {
    try{ localStorage.setItem('sf_autovoice', $('autoVoice').checked ? '1' : '0'); }catch(e){}
  });
});
</script>
</body>
</html>"""
