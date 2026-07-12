#!/usr/bin/env python3
"""Trading Library RAG — Web Backend (Flask)"""

import json, os, subprocess, sys, uuid, yaml
from pathlib import Path
from datetime import datetime
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

PROJECT = Path(__file__).resolve().parent.parent
ANALYZE = PROJECT / "analyze.py"
QUERY = PROJECT / "query_rag.py"
DATA = PROJECT / "web" / "data"
HISTORY = DATA / "history.json"
CONFIG_FILE = PROJECT / "config.yaml"
DATA.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, static_folder="../static", template_folder="../templates")
CORS(app)

@app.route("/")
def index():
    html = (Path(__file__).parent / "templates" / "index.html").read_text()
    return html, 200, {"Content-Type": "text/html; charset=utf-8"}

# ── Config ──
def load_config_raw():
    if CONFIG_FILE.exists():
        return yaml.safe_load(CONFIG_FILE.read_text()) or {}
    default = CONFIG_FILE.with_name("config.default.yaml")
    if default.exists():
        return yaml.safe_load(default.read_text()) or {}
    return {}

def save_config_raw(cfg):
    with open(CONFIG_FILE, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)

@app.route("/api/config", methods=["GET", "POST"])
def config():
    if request.method == "POST":
        cfg = request.json or {}
        mp = cfg.get("model", {}).get("path", "")
        if mp:
            expanded = os.path.expanduser(mp)
            if not os.path.exists(expanded):
                return jsonify({"error": f"Model not found: {expanded}"}), 400
        save_config_raw(cfg)
        return jsonify({"status": "saved"})
    return jsonify(load_config_raw())

# ── History ──
def load_history():
    if HISTORY.exists():
        return json.loads(HISTORY.read_text())
    return []

def save_history(entry):
    h = load_history()
    h.insert(0, entry)
    while len(h) > 100:
        h.pop()
    HISTORY.write_text(json.dumps(h, indent=2))

# ── API routes ──
@app.route("/api/health")
def health():
    return jsonify({"ok": True, "time": datetime.now().isoformat()})

@app.route("/api/search", methods=["POST"])
def search():
    data = request.json or {}
    q = data.get("query", "")
    k = int(data.get("top_k", 5))
    if not q:
        return jsonify({"error": "query required"}), 400
    r = subprocess.run([sys.executable, str(QUERY), q, "--top-k", str(k)],
                       capture_output=True, text=True, timeout=60)
    return jsonify({"raw": r.stdout, "query": q})

@app.route("/api/analyze", methods=["POST"])
def analyze():
    data = request.json or {}
    tickers = data.get("tickers", [])
    lang = data.get("lang", "en")
    if isinstance(tickers, str):
        tickers = [t.strip().upper() for t in tickers.replace(",", " ").split() if t.strip()]
    if not tickers:
        return jsonify({"error": "tickers required"}), 400
    aid = uuid.uuid4().hex[:8]
    try:
        r = subprocess.run([sys.executable, str(ANALYZE)] + tickers +
                           ["--lang", lang, "-q"],
                           capture_output=True, text=True, timeout=600)
        entry = {"id": aid, "tickers": tickers, "lang": lang,
                 "time": datetime.now().isoformat(),
                 "status": "ok" if r.returncode == 0 else "error",
                 "output": r.stdout, "stderr": r.stderr}
        save_history(entry)
        return jsonify(entry)
    except subprocess.TimeoutExpired:
        entry = {"id": aid, "tickers": tickers, "lang": lang,
                 "time": datetime.now().isoformat(),
                 "status": "timeout", "output": "", "stderr": "timed out >600s"}
        save_history(entry)
        return jsonify(entry), 504

@app.route("/api/history")
def get_history():
    return jsonify(load_history()[:50])

@app.route("/api/history/<aid>")
def get_history_item(aid):
    for h in load_history():
        if h["id"] == aid:
            return jsonify(h)
    return jsonify({"error": "not found"}), 404

@app.route("/api/pdf", methods=["POST"])
def generate_pdf():
    data = request.json or {}
    content = data.get("content", "")
    tickers = data.get("tickers", "analysis")
    try:
        from weasyprint import HTML
    except ImportError:
        return jsonify({"error": "weasyprint not installed"}), 500
    pdf_dir = DATA / "reports"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"report_{ts}.pdf"
    path = pdf_dir / name
    safe = content.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    safe = safe.replace("\n", "<br>")
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<style>body{{font-family:sans-serif;margin:2cm;font-size:11pt;line-height:1.6}}
h2{{color:#1a1a2e;border-bottom:2px solid #e94560;padding-bottom:4px}}</style></head><body>
<h2>📊 Analysis: {', '.join(tickers)}</h2>
<p>{datetime.now().strftime('%Y-%m-%d %H:%M')} GMT+8</p>
<pre style="white-space:pre-wrap;font-family:sans-serif;font-size:10pt">{safe}</pre></body></html>"""
    HTML(string=html).write_pdf(str(path))
    return jsonify({"path": str(path), "name": name})

@app.route("/api/reports")
def list_reports():
    files = sorted((DATA / "reports").glob("*.pdf"), key=os.path.getmtime, reverse=True)
    return jsonify([{"name": f.name, "size": f.stat().st_size,
                     "time": datetime.fromtimestamp(f.stat().st_mtime).isoformat()} for f in files[:20]])

@app.route("/api/reports/<name>")
def get_report(name):
    path = DATA / "reports" / name
    if path.exists():
        return send_file(str(path), mimetype="application/pdf")
    return jsonify({"error": "not found"}), 404

@app.route("/api/stats")
def stats():
    try:
        import chromadb
        dbp = PROJECT / "ebooks_rag_db"
        col = chromadb.PersistentClient(path=str(dbp)).get_collection("ebooks")
        size = sum(f.stat().st_size for f in dbp.rglob("*") if f.is_file())
        return jsonify({"chunks": col.count(), "db_gb": round(size / 1e9, 2), "history": len(load_history())})
    except:
        return jsonify({"chunks": 0, "db_gb": 0, "history": 0})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7376))
    print(f" → http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=True)
