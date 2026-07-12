#!/usr/bin/env python3
"""Oldschool Investor — Web Backend (Flask)"""

import json, os, subprocess, sys, uuid, yaml, logging
from pathlib import Path
from datetime import datetime
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

PROJECT = Path(__file__).resolve().parent.parent
ANALYZE = PROJECT / "analyze.py"
QUERY = PROJECT / "query_rag.py"
DATA = PROJECT / "web" / "data"
HISTORY = DATA / "history.json"

# Config: user home first, fallback to project
USER_CONFIG = Path("~/.config/oldschool-investor/config.yaml").expanduser()
PROJECT_CONFIG = PROJECT / "config.yaml"
CONFIG_FILE = USER_CONFIG if USER_CONFIG.exists() else PROJECT_CONFIG
DEFAULT_CONFIG = PROJECT / "config.default.yaml"
DATA.mkdir(parents=True, exist_ok=True)

# ── Logging ──
log_fp = DATA / "server.log"
logging.basicConfig(
    filename=str(log_fp), level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    filemode="a"
)
log = logging.getLogger(__name__)
log.info("=== Server starting ===")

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
    if DEFAULT_CONFIG.exists():
        return yaml.safe_load(DEFAULT_CONFIG.read_text()) or {}
    return {}

def save_cfg(c):
    # Always save to user config dir
    path = Path("~/.config/oldschool-investor/config.yaml").expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(c, f, default_flow_style=False)
    log.info(f"Config saved to {path}: {json.dumps(c, default=str)[:200]}")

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

# ── Cloud helpers ──
def cloud_completion(messages, model, api_url, api_key, max_tokens=800, temp=0.2):
    import urllib.request
    url = api_url.rstrip("/") + "/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
    }).encode()
    log.info(f"Cloud API call: model={model} url={url} messages_len={sum(len(m.get('content','')) for m in messages)}")
    req = urllib.request.Request(url, data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"})
    resp = urllib.request.urlopen(req, timeout=180)
    data = json.loads(resp.read())
    reply = data["choices"][0]["message"]["content"]
    log.info(f"Cloud API response: {len(reply)} chars, model={data.get('model','?')}")
    return reply, data.get("model", model)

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

@app.route("/api/logs")
def get_logs():
    if log_fp.exists():
        lines = log_fp.read_text().split("\n")[-100:]
        return jsonify({"logs": lines})
    return jsonify({"logs": ["no logs"]})

@app.route("/api/cloud/test", methods=["POST"])
def cloud_test():
    d = request.json or {}
    url = d.get("url", "").rstrip("/")
    key = d.get("key", "")
    model = d.get("model", "")
    if not url or not key:
        return jsonify({"ok": False, "error": "URL and API key required"}), 400
    try:
        import urllib.request
        models_url = url + "/models"
        req = urllib.request.Request(models_url, headers={"Authorization": f"Bearer {key}"})
        resp = urllib.request.urlopen(req, timeout=15)
        models_data = json.loads(resp.read())
        available = [m["id"] for m in models_data.get("data", [])]
        reply = ""
        if model:
            reply, _ = cloud_completion(
                [{"role": "user", "content": "Reply with just: OK"}],
                model, url, key, max_tokens=10, temp=0)
        log.info(f"Cloud test: {len(available)} models found, reply={reply[:50]}")
        return jsonify({"ok": True, "reply": reply, "models": available[:50], "model_count": len(available)})
    except Exception as e:
        log.error(f"Cloud test failed: {e}")
        return jsonify({"ok": False, "error": str(e)})

# ── Core: cloud analysis ──
def cloud_analyze_ticker(ticker, lang, api_url, api_key, api_model):
    """Run full analysis for one ticker using cloud API."""
    log.info(f"Cloud analyze: {ticker}")

    # 1. Market data
    market_lines = []
    try:
        import urllib.request
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=1y&interval=1d"
        r = urllib.request.urlopen(urllib.request.Request(url,
            headers={"User-Agent": "Mozilla/5.0"}), timeout=15)
        j = json.loads(r.read())
        m = j["chart"]["result"][0]["meta"]
        p = m.get("regularMarketPrice", "?")
        h = m.get("fiftyTwoWeekHigh", "?")
        l = m.get("fiftyTwoWeekLow", "?")
        n = m.get("longName") or m.get("shortName") or ticker
        name = m.get("exchangeName", "")
        market_lines.append(f"Price: ${p} | 52wk: ${l} - ${h}")

        # 3mo for MA
        try:
            url3 = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=3mo&interval=1d"
            r3 = urllib.request.urlopen(urllib.request.Request(url3,
                headers={"User-Agent": "Mozilla/5.0"}), timeout=15)
            j3 = json.loads(r3.read())
            c3 = [c for c in j3["chart"]["result"][0]["indicators"]["quote"][0]["close"] if c]
            if c3:
                ret3 = (c3[-1]/c3[0]-1)*100
                ma20 = sum(c3[-20:])/min(20,len(c3))
                market_lines.append(f"3mo return: {ret3:+.1f}% | MA20: ${ma20:.2f}")
                market_lines.append(f"3mo range: ${min(c3):.2f} - ${max(c3):.2f}")
        except:
            pass
        log.info(f"  Market data: {n} ${p}")
    except Exception as e:
        log.warning(f"  Market data failed: {e}")
        n = ticker
        market_lines.append("Market data unavailable")

    # 2. RAG insights
    rag_lines = []
    try:
        for q in [
            f"{ticker} stock analysis fundamentals valuation",
            f"{ticker} technical analysis trend",
        ]:
            r = subprocess.run([sys.executable, str(QUERY), q, "--top-k", "2"],
                               capture_output=True, text=True, timeout=60)
            if r.stdout.strip():
                rag_lines.append(r.stdout[:2000])
        log.info(f"  RAG: {sum(len(x) for x in rag_lines)} chars")
    except Exception as e:
        log.warning(f"  RAG failed: {e}")

    # 3. Build prompt
    if lang == "zh-CN":
        system = "你是一位拥有110+本交易投资书籍知识的资深投资分析师。分析以下股票/ETF并提供结构化结论。"
        verdict_fmt = "结论：买入 / 卖出 / 持有 / 减仓 / 加仓"
        conf_fmt = "信心：高 / 中 / 低"
        market_label = "市场数据"
        lib_label = "图书馆洞察"
        task_label = "请按以下格式输出分析："
        key_reason = "**关键理由：**"
        analysis = "**分析：**"
        bull = "- 看多理由（图书馆支撑）："
        bear = "- 看空理由（图书馆支撑）："
        action = "**操作：**"
        rec = "- 建议："
        stop = "- 建议止损/目标："
    else:
        system = "You are an investment analyst with knowledge from 110+ trading books including Graham's Intelligent Investor, O'Neil's CAN SLIM, Market Wizards, and technical analysis classics."
        verdict_fmt = "**Verdict:** BUY / SELL / HOLD / TRIM / ACCUMULATE"
        conf_fmt = "**Confidence:** High / Moderate / Low"
        market_label = "Market Data"
        lib_label = "Library Insights"
        task_label = "Provide analysis in this exact format:"
        key_reason = "**Key Reason:**"
        analysis = "**Analysis:**"
        bull = "- Bull case (library-backed):"
        bear = "- Bear case (library-backed):"
        action = "**Action:**"
        rec = "- Recommendation:"
        stop = "- Suggested stop/target:"

    market_text = "\n".join(market_lines)
    rag_text = "\n\n".join(rag_lines)[:3000]

    user = f"""Analysis request for {ticker} - {n}

Market data:
{market_text}

Library:
{rag_text}

---

{verdict_fmt}
{conf_fmt}
{key_reason} One sentence

{analysis}
{bull}
{bear}

{action}
{rec}
{stop}"""

    log.info(f"  Prompt built: market={len(market_text)} rag={len(rag_text)} total={len(user)}")

    # 4. Call cloud API
    try:
        reply, used_model = cloud_completion(
            [{"role": "system", "content": system},
             {"role": "user", "content": user}],
            api_model, api_url, api_key, max_tokens=800, temp=0.2
        )
        log.info(f"  Reply: {len(reply)} chars")
        via_label = "分析模型：" if lang == "zh-CN" else "Analyzed via"
        return reply + f"\n\n---\n*{via_label} {used_model}*"
    except Exception as e:
        log.error(f"  Cloud API error: {e}")
        return f"**Error:** {e}"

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
    cfg = load_cfg()
    m = cfg.get("model", {})
    is_cloud = m.get("api_url") and m.get("api_key")
    log.info(f"=== Analyze {aid}: tickers={tickers} lang={lang} mode={'cloud' if is_cloud else 'local'} ===")

    try:
        if is_cloud:
            outputs = []
            for ticker in tickers:
                result = cloud_analyze_ticker(ticker, lang, m["api_url"], m["api_key"], m.get("api_model", "deepseek-v4-flash"))
                outputs.append(f"## {ticker}\n\n{result}")
            output = "\n\n---\n\n".join(outputs)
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
        log.info(f"Result: {len(output)} chars, status={status}")
        return jsonify(entry)
    except subprocess.TimeoutExpired:
        entry = {"id": aid, "tickers": tickers, "lang": lang,
                 "time": datetime.now().isoformat(),
                 "status": "timeout", "output": "", "stderr": "timed out"}
        save_history(entry)
        return jsonify(entry), 504
    except Exception as e:
        log.error(f"Analyze error: {e}")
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

# ── Markdown → HTML ──
def render_markdown(text):
    """Convert markdown text to safe HTML for PDF rendering."""
    from markdown_it import MarkdownIt
    md = MarkdownIt()
    html = md.render(text)
    return f'''<div class="md-body">
{html}
</div>'''


# ── PDF ──
@app.route("/api/pdf", methods=["POST"])
def gen_pdf():
    d = request.json or {}
    content = d.get("content", "")
    tickers = d.get("tickers", "analysis")
    lang = d.get("lang", "en")
    try:
        from weasyprint import HTML
    except ImportError:
        return jsonify({"error": "weasyprint not installed"}), 500

    title = "📊 分析报告" if lang == "zh-CN" else "📊 Analysis"
    if tickers:
        label = "" if isinstance(tickers, str) else ", ".join(tickers)
        title = f"📊 分析：{label}" if lang == "zh-CN" else f"📊 Analysis: {label}"

    pdf_dir = DATA / "reports"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"report_{ts}.pdf"
    fp = pdf_dir / name
    rendered = render_markdown(content)
    h = f"""<!DOCTYPE html><html lang="en"><meta charset="utf-8">
<style>
body{{font-family:sans-serif;margin:2cm;font-size:11pt;line-height:1.8;color:#1a1a1a}}
h1,h2,h3{{color:#1a1a2e}}
h2{{border-bottom:2px solid #e94560;padding-bottom:4px}}
pre{{background:#f5f5f5;padding:10px 14px;border-radius:6px;overflow-x:auto;font-size:10pt}}
code{{background:#f0f0f0;padding:1px 4px;border-radius:3px;font-size:10pt}}
ul,ol{{margin:6px 0 6px 22px}}
li{{margin:2px 0}}
hr{{border:none;border-top:2px solid #ddd;margin:16px 0}}
blockquote{{border-left:4px solid #e94560;padding:4px 14px;margin:8px 0;color:#555;font-style:italic}}
.md-body strong{{color:#1a1a2e}}
.md-body em{{color:#666}}
</style>
<h1>{title}</h1>
<p style="color:#888">{datetime.now().strftime('%Y-%m-%d %H:%M')} GMT+8</p>
{rendered}</html>"""
    HTML(string=h).write_pdf(str(fp))
    log.info(f"PDF generated: {name}")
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
