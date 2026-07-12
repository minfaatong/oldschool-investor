#!/usr/bin/env python3
"""Trading Library RAG — Web Backend (Flask)"""

import json, os, subprocess, sys, uuid
from pathlib import Path
from datetime import datetime
from flask import Flask, request, jsonify, send_file, render_template
from flask_cors import CORS

PROJECT = Path.home() / "Documents/trading-library-rag"
ANALYZE = PROJECT / "analyze.py"
QUERY = PROJECT / "query_rag.py"
DATA = PROJECT / "web" / "data"
REPORTS = DATA / "reports"
HISTORY = DATA / "history.json"
DATA.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, static_folder="../static", template_folder="../templates")
CORS(app)

def load_history():
    if HISTORY.exists():
        return json.loads(HISTORY.read_text())
    return []

def save_history(entry):
    h = load_history()
    h.insert(0, entry)
    HISTORY.write_text(json.dumps(h, indent=2))

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/health")
def health():
    return jsonify({"ok": True, "time": datetime.now().isoformat()})

@app.route("/api/search", methods=["POST"])
def search():
    data = request.json or {}
    q = data.get("query", "")
    k = data.get("top_k", 5)
    if not q:
        return jsonify({"error": "query required"}), 400
    try:
        r = subprocess.run([sys.executable, str(QUERY), q, "--top-k", str(k)],
                           capture_output=True, text=True, timeout=60)
        return jsonify({"raw": r.stdout, "query": q})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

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
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/history")
def get_history():
    return jsonify(load_history()[:50])

@app.route("/api/history/<aid>")
def get_history_item(aid):
    for h in load_history():
        if h["id"] == aid:
            return jsonify(h)
    return jsonify({"error": "not found"}), 404

@app.route("/api/stats")
def stats():
    try:
        import chromadb
        dbp = PROJECT / "ebooks_rag_db"
        col = chromadb.PersistentClient(path=str(dbp)).get_collection("ebooks")
        size = sum(f.stat().st_size for f in dbp.rglob("*") if f.is_file())
        return jsonify({"chunks": col.count(), "db_gb": round(size/1e9, 2),
                        "history": len(load_history())})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7376))
    print(f" → http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
