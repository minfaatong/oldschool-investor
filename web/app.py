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
def load_cfg():
    if CONFIG_FILE.exists():
        return yaml.safe_load(CONFIG_FILE.read_text()) or {}
    d = CONFIG_FILE.with_name("config.default.yaml")
    return yaml.safe_load(d.read_text()) if d.exists() else {}

def save_cfg(c):
    with open(CONFIG_FILE, "w") as f:
        yaml.dump(c, f, default_flow_style=False)

@app.route("/api/config", methods=["GET", "POST"])
def config():
    if request.method == "POST":
        c = request.json or {}
        save_cfg(c)
        return jsonify({"status": "saved", "time": datetime.now().isoformat()})
    return jsonify(load_cfg())

# ── History ──
def load_history():
    if HISTORY.exists():
        return json.loads(HISTORY.read_text())
    return []

def save_history(e):
    h = load_history()
    h.insert(0, e)
    while len(h) > 100: h.pop()
    HISTORY.write_text(json.dumps(h, indent=2))

# ── Cloud API helpers ──
def cloud_completion(messages, model, api_url, api_key, max_tokens=600, temp=0.2):
    import urllib.request
    url = api_url.rstrip("/") + "/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
    }).encode()
    req = urllib.request.Request(url, data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"})
    resp = urllib.request.urlopen(req, timeout=180)
    return json.loads(resp.read())

def cloud_list_models(api_url, api_key):
    import urllib.request
    url = api_url.rstrip("/") + "/models"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
    resp = urllib.request.urlopen(req, timeout=15)
    return json.loads(resp.read())

# ── Routes ──
@app.route("/api/health")
def health():
    return jsonify({"ok": True, "time": datetime.now().isoformat()})

@app.route("/api/search", methods=["POST"])
def search():
    d = request.json or {}
    q, k = d.get("query", ""), int(d.get("top_k", 5))
    if not q: return jsonify({"error": "query required"}), 400
    r = subprocess.run([sys.executable, str(QUERY), q, "--top-k", str(k)],
                       capture_output=True, text=True, timeout=60)
    return jsonify({"raw": r.stdout, "query": q})

# ── Cloud: test connection + fetch models ──
@app.route("/api/cloud/test", methods=["POST"])
def cloud_test():
    d = request.json or {}
    url = d.get("url", "").rstrip("/")
    key = d.get("key", "")
    model = d.get("model", "")
    if not url or not key:
        return jsonify({"ok": False, "error": "URL and API key required"}), 400
    try:
        # First try listing models (works for DeepSeek, OpenAI, etc)
        models_resp = cloud_list_models(url, key)
        available = [m["id"] for m in models_resp.get("data", [])]
        # Then do a quick chat test
        reply = ""
        if model:
            try:
                resp = cloud_completion(
                    [{"role": "user", "content": "Reply OK in 1 word"}],
                    model, url, key, max_tokens=10, temp=0
                )
                reply = resp["choices"][0]["message"]["content"]
            except:
                reply = "model test skipped"
        return jsonify({
            "ok": True,
            "reply": reply,
            "models": available[:50],
            "model_count": len(available)
        })
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})

# ── Analyze ──
def build_analysis_prompt(tickers, cfg):
    """Build system + user prompt for cloud analysis."""
    lang = cfg.get("output", {}).get("lang", "en")

    if lang == "zh-CN":
        system = "你是一位拥有110+本交易投资书籍知识的资深投资分析师。分析以下股票/ETF并提供结构化结论。"
        verdict_label = "结论：买入 / 卖出 / 持有 / 减仓 / 加仓"
        conf_label = "信心：高 / 中 / 低"
    else:
        system = "You are an investment analyst with knowledge from 110+ trading books including Graham's Intelligent Investor, O'Neil's CAN SLIM, Market Wizards, and technical analysis classics."
        verdict_label = "**Verdict:** BUY / SELL / HOLD / TRIM / ACCUMULATE"
        conf_label = "**Confidence:** High / Moderate / Low"

    user_parts = []
    import urllib.request
    for ticker in tickers:
        # Market data
        market_info = "N/A"
        try:
            url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=1y&interval=1d"
            r = urllib.request.urlopen(urllib.request.Request(url,
                headers={"User-Agent": "Mozilla/5.0"}), timeout=15)
            j = json.loads(r.read())
            m = j["chart"]["result"][0]["meta"]
            p = m.get("regularMarketPrice", "?")
            h = m.get("fiftyTwoWeekHigh", "?")
            l = m.get("fiftyTwoWeekLow", "?")
            n = m.get("longName") or m.get("shortName") or ticker
            # 3mo data for MA
            try:
                url3 = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=3mo&interval=1d"
                r3 = urllib.request.urlopen(urllib.request.Request(url3,
                    headers={"User-Agent": "Mozilla/5.0"}), timeout=15)
                j3 = json.loads(r3.read())
                c3 = [c for c in j3["chart"]["result"][0]["indicators"]["quote"][0]["close"] if c]
                ma20 = round(sum(c3[-20:])/min(20,len(c3)), 2) if c3 else "?"
            except:
                ma20 = "?"
            market_info = f"${p} | 52wk: ${l}-${h} | MA20: ${ma20}"
        except:
            n = ticker

        # RAG insights
        rag = ""
        try:
            r = subprocess.run([sys.executable, str(QUERY),
                f"valuation analysis technicals {ticker}", "--top-k", "2"],
                capture_output=True, text=True, timeout=60)
            rag = r.stdout[:1500]
        except:
            pass

        user_parts.append(f"""
## {ticker} - {n}
Market: {market_info}

Library Insights:
{rag}
""")

    user_prompt = f"""
{chr(10).join(user_parts)}

## Task
Provide analysis for each ticker in this exact format:

{ticker_labels[0] if False else ""}
{verdict_label}
{conf_label}
**Key Reason:** One sentence

**Analysis:**
- Bull case:
- Bear case:

**Action:**
- Recommendation:
- Stop/target:

"""
    return system, user_prompt

@app.route("/api/analyze", methods=["POST"])
def analyze():
    data = request.json or {}
    tickers = data.get("tickers", [])
    lang = data.get("lang", "en")
    if isinstance(tickers, str):
        tickers = [t.strip().upper() for t in tickers.replace(",", " ").split() if t.strip()]
    if not tickers: return jsonify({"error": "tickers required"}), 400
    aid = uuid.uuid4().hex[:8]
    cfg = load_cfg()
    m = cfg.get("model", {})
    is_cloud = m.get("api_url") and m.get("api_key")

    try:
        if is_cloud:
            api_url = m["api_url"]
            api_key = m["api_key"]
            api_model = m.get("api_model", "deepseek-v4-flash")

            system, user = build_analysis_prompt(tickers, cfg)
            resp = cloud_completion(
                [{"role": "system", "content": system},
                 {"role": "user", "content": user}],
                api_model, api_url, api_key,
                max_tokens=800, temp=0.2
            )
            result = resp["choices"][0]["message"]["content"]
            model_used = resp.get("model", api_model)
            output = result + f"\n\n---\n*Analyzed via {model_used}*"
            status = "ok"
        else:
            r = subprocess.run([sys.executable, str(ANALYZE)] + tickers +
                               ["--lang", lang, "-q"],
                               capture_output=True, text=True, timeout=600)
            output = r.stdout
            status = "ok" if r.returncode == 0 else "error"

        entry = {"id": aid, "tickers": tickers, "lang": lang,
                 "time": datetime.now().isoformat(),
                 "status": status, "output": output}
        save_history(entry)
        return jsonify(entry)
    except subprocess.TimeoutExpired:
        entry = {"id": aid, "tickers": tickers, "lang": lang,
                 "time": datetime.now().isoformat(),
                 "status": "timeout", "output": "", "stderr": "timed out"}
        save_history(entry)
        return jsonify(entry), 504
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── History ──
@app.route("/api/history")
def get_history():
    return jsonify(load_history()[:50])

@app.route("/api/history/<aid>")
def get_history_item(aid):
    for h in load_history():
        if h["id"] == aid: return jsonify(h)
    return jsonify({"error": "not found"}), 404

# ── PDF ──
@app.route("/api/pdf", methods=["POST"])
def generate_pdf():
    d = request.json or {}
    content = d.get("content", "")
    tickers = d.get("tickers", "analysis")
    try:
        from weasyprint import HTML
    except ImportError:
        return jsonify({"error": "weasyprint not installed"}), 500
    pdf_dir = DATA / "reports"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"report_{ts}.pdf"
    fp = pdf_dir / name
    safe = content.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;").replace("\n","<br>")
    h = f"""<!DOCTYPE html><html><meta charset="utf-8">
<style>body{{font-family:sans-serif;margin:2cm;font-size:11pt;line-height:1.6}}
h2{{color:#1a1a2e;border-bottom:2px solid #e94560}}</style>
<h2>📊 Analysis: {', '.join(tickers)}</h2>
<p>{datetime.now().strftime('%Y-%m-%d %H:%M')} GMT+8</p>
<pre style="white-space:pre-wrap;font-family:sans-serif">{safe}</pre></html>"""
    HTML(string=h).write_pdf(str(fp))
    return jsonify({"name": name})

@app.route("/api/reports")
def list_reports():
    files = sorted((DATA/"reports").glob("*.pdf"), key=os.path.getmtime, reverse=True)
    return jsonify([{"name":f.name,"size":f.stat().st_size,"time":datetime.fromtimestamp(f.stat().st_mtime).isoformat()} for f in files[:20]])

@app.route("/api/reports/<name>")
def get_report(name):
    fp = DATA/"reports"/name
    if fp.exists(): return send_file(str(fp), mimetype="application/pdf")
    return jsonify({"error": "not found"}), 404

@app.route("/api/stats")
def stats():
    try:
        import chromadb
        dbp = PROJECT / "ebooks_rag_db"
        col = chromadb.PersistentClient(path=str(dbp)).get_collection("ebooks")
        size = sum(f.stat().st_size for f in dbp.rglob("*") if f.is_file())
        cfg = load_cfg()
        model_name = cfg.get("model", {}).get("api_model", "local")
        return jsonify({"chunks": col.count(), "db_gb": round(size/1e9, 2),
                        "history": len(load_history()), "model": model_name})
    except Exception as e:
        return jsonify({"chunks": 0, "db_gb": 0, "history": 0, "model": "?"})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7376))
    print(f" → http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=True)
