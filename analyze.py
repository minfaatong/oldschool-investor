#!/usr/bin/env python3
"""
Trading Library RAG — Investment Analysis Orchestrator (Layer 2)

Synthesis engine: RAG insights + live market data → investment verdicts
via local LLM inference (Gemma 4B, BitNet, or any GGUF model).

Usage:
  python3 analyze.py SCHD BAC SPYD
  python3 analyze.py INTC,IAU,SPCX --lang zh-CN --model ~/models/bitnet1b.gguf --cpu
  python3 analyze.py --help
"""

import argparse
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from datetime import datetime, timezone

# ── Paths ────────────────────────────────────────────────────────────────

PROJECT_DIR = Path.home() / "Documents/trading-library-rag"
RAG_SCRIPT = PROJECT_DIR / "query_rag.py"
USER_CONFIG = Path("~/.config/oldschool-investor/config.yaml").expanduser()
DEFAULT_CONFIG = PROJECT_DIR / "config.yaml"
DEFAULT_CONFIG_TEMPLATE = PROJECT_DIR / "config.default.yaml"


# ── Config loading ───────────────────────────────────────────────────────

def load_config() -> dict:
    """Load config from user home, project, or default template."""
    import yaml
    for path in [USER_CONFIG, DEFAULT_CONFIG, DEFAULT_CONFIG_TEMPLATE]:
        if path.exists():
            with open(path) as f:
                return yaml.safe_load(f) or {}
    return {}


def merge_config(cli_args: dict, config: dict) -> dict:
    """CLI args override config file values."""
    cfg = config.copy()

    # Model section
    model = dict(config.get("model", {}))
    if cli_args.get("model_path"):
        model["path"] = cli_args["model_path"]
    if cli_args.get("gpu_layers") is not None:
        model["gpu_layers"] = cli_args["gpu_layers"]
    if cli_args.get("context") is not None:
        model["context"] = cli_args["context"]
    if cli_args.get("max_tokens") is not None:
        model["max_tokens"] = cli_args["max_tokens"]
    if cli_args.get("temperature") is not None:
        model["temperature"] = cli_args["temperature"]
    cfg["model"] = model

    # Output section
    output = dict(config.get("output", {}))
    if cli_args.get("lang"):
        output["lang"] = cli_args["lang"]
    if cli_args.get("pdf"):
        output["pdf"] = True
    output.setdefault("pdf_dir", "~/Documents/trading-library-rag/reports")
    cfg["output"] = output

    # RAG section
    rag = dict(config.get("rag", {}))
    rag.setdefault("max_insights", 4)
    rag.setdefault("top_k", 2)
    rag.setdefault("queries_per_type", 2)
    cfg["rag"] = rag

    # Market section
    mkt = dict(config.get("market", {}))
    mkt.setdefault("user_agent", "Mozilla/5.0")
    mkt.setdefault("timeout", 15)
    cfg["market"] = mkt

    return cfg


# ── CLI ──────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Trading Library RAG — Investment Analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              %(prog)s SCHD BAC                          # space-separated
              %(prog)s INTC,IAU,SPYD                     # comma-separated
              %(prog)s AAPL --model ~/models/bitnet.gguf  # custom model
              %(prog)s META --cpu                          # CPU-only
              %(prog)s HSBC --lang zh-CN                   # Chinese output
        """),
    )
    p.add_argument("tickers", nargs="+", help="Ticker symbols (space or comma separated)")
    p.add_argument("--model", "-m", help="Override model path (GGUF file)")
    p.add_argument("--gpu-layers", type=int, help="GPU layers (-1 all, 0 CPU)")
    p.add_argument("--cpu", action="store_true", help="Shortcut for --gpu-layers 0")
    p.add_argument("--context", type=int, help="Context window size")
    p.add_argument("--max-tokens", type=int, help="Max tokens per ticker")
    p.add_argument("--temperature", type=float, help="LLM temperature (0.0-1.0)")
    p.add_argument("--lang", choices=["en", "zh-CN"], help="Output language")
    p.add_argument("--pdf", action="store_true", help="Generate PDF report")
    p.add_argument("--quiet", "-q", action="store_true", help="Minimal output")
    return p


def parse_ticker_arg(args: list) -> list:
    """Parse tickers that may be space-separated or comma-separated."""
    tickers = []
    for a in args:
        for part in a.replace(",", " ").split():
            t = part.strip().upper()
            if t:
                tickers.append(t)
    return tickers


# ── Market Data ──────────────────────────────────────────────────────────

def fetch_market_data(ticker: str, user_agent: str, timeout: int) -> dict:
    """Fetch live market data from Yahoo Finance."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=1y&interval=1d"
    result = subprocess.run(
        ["curl", "-s", "-H", f"User-Agent: {user_agent}", url],
        capture_output=True, text=True, timeout=timeout
    )
    data = json.loads(result.stdout)
    r = data["chart"]["result"][0]
    meta = r["meta"]
    q = r["indicators"]["quote"][0]
    closes = [c for c in q["close"] if c is not None]
    volumes = [v for v in q["volume"] if v is not None]

    info = {
        "ticker": meta.get("symbol", ticker),
        "name": meta.get("longName") or meta.get("shortName", ""),
        "price": meta.get("regularMarketPrice", closes[-1] if closes else 0),
        "high_52w": meta.get("fiftyTwoWeekHigh", "?"),
        "low_52w": meta.get("fiftyTwoWeekLow", "?"),
        "instrument": meta.get("instrumentType", "?"),
        "exchange": meta.get("exchangeName", "?"),
        "return_1yr": f"{(closes[-1]/closes[0]-1)*100:+.1f}%" if closes else "?",
    }

    # 3-month data for technicals
    url3 = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=3mo&interval=1d"
    r3 = subprocess.run(
        ["curl", "-s", "-H", f"User-Agent: {user_agent}", url3],
        capture_output=True, text=True, timeout=timeout
    )
    d3 = json.loads(r3.stdout)
    c3 = [c for c in d3["chart"]["result"][0]["indicators"]["quote"][0]["close"] if c is not None]
    if c3:
        info["return_3mo"] = f"{(c3[-1]/c3[0]-1)*100:+.1f}%"
        info["high_3mo"] = max(c3)
        info["low_3mo"] = min(c3)
        info["ma20"] = round(sum(c3[-20:]) / min(20, len(c3)), 2)
        info["from_3mo_high"] = f"{(c3[-1]/max(c3)-1)*100:+.1f}%"
    if volumes:
        info["avg_vol_20d"] = sum(volumes[-20:]) // min(20, len(volumes))

    return info


# ── Ticker Type Detection ────────────────────────────────────────────────

def detect_ticker_type(ticker: str, info: dict) -> str:
    """Auto-detect ticker type for RAG query selection."""
    name = info.get("name", "").lower()
    inst = info.get("instrument", "")
    tl = ticker.lower()

    if "space" in name or "exploration" in name:
        return "pre_ipo"
    if tl in ("intc", "amd", "nvda", "qcom", "mu", "tsm"):
        return "tech_turnaround"
    if tl in ("bac", "c", "jpm", "wfc", "hsbc", "gs", "ms"):
        return "bank"
    if tl in ("baba", "tcehy", "nio", "jd", "pdd"):
        return "international"
    if inst == "ETF":
        if any(w in name for w in ("gold", "silver", "precious", "commodity")):
            return "commodity"
        return "etf"
    return "stock"


# ── RAG Queries ──────────────────────────────────────────────────────────

TICKER_QUERIES = {
    "stock": [
        "value investing margin of safety intrinsic value stock analysis",
        "buy sell hold decision framework exit criteria risk management",
        "stock analysis fundamentals competitive position earnings",
    ],
    "etf": [
        "dividend investing high dividend yield ETF income portfolio strategy",
        "dividend growth investing dividend aristocrats quality dividend strategy",
        "value investing defensive portfolio buy and hold strategy",
    ],
    "commodity": [
        "gold precious metals commodity investing inflation hedge gold ETF",
        "commodity trading trends analysis investing in gold",
    ],
    "bank": [
        "banking stocks analysis large bank financial sector value investing",
        "interest rates bank profitability net interest margin investing",
        "value investing financial stocks Graham approach",
    ],
    "tech_turnaround": [
        "technology turnaround stocks distressed investing recovery",
        "trailing stop loss protecting profits momentum trading",
        "growth stocks valuation earnings momentum CAN SLIM",
    ],
    "pre_ipo": [
        "IPO analysis pre-IPO investing private company risks liquidity",
        "venture capital investing speculative high risk high reward",
    ],
    "international": [
        "international investing diversified global stocks ADR analysis",
        "foreign stock investing currency risk international diversification",
    ],
}


def query_rag(query: str, top_k: int = 3) -> list:
    """Run a RAG query and return structured results."""
    result = subprocess.run(
        [sys.executable, str(RAG_SCRIPT), query, "--top-k", str(top_k)],
        capture_output=True, text=True, timeout=60
    )
    lines = result.stdout.split("\n")
    chunks = []
    current = {}
    for line in lines:
        if line.startswith("[") and "Score:" in line:
            if current:
                chunks.append(current)
            current = {"score": None, "title": "", "source": "", "text": ""}
            parts = line.split("|")
            score_part = parts[0].replace("[", "").strip()
            try:
                current["score"] = float(score_part.split(":")[1].strip())
            except:
                pass
            if len(parts) > 1:
                current["title"] = parts[1].strip()
        elif line.startswith("    Source:"):
            current["source"] = line.replace("    Source:", "").strip()
        elif line.strip() and not line.startswith("    ---") and not line.startswith("    ...") and not line.startswith("==="):
            if current:
                current.setdefault("text", "")
                current["text"] += line.strip() + " "
    if current:
        chunks.append(current)
    return chunks


def get_rag_insights(ticker_type: str, config: dict) -> list:
    """Get RAG insights for a ticker type."""
    queries = TICKER_QUERIES.get(ticker_type, TICKER_QUERIES["stock"])
    max_insights = config["rag"]["max_insights"]
    top_k = config["rag"]["top_k"]

    insights = []
    seen = set()
    for q in queries:
        results = query_rag(q, top_k=top_k)
        for r in results:
            key = (r.get("title", ""), r.get("text", "")[:100])
            if key not in seen and r.get("text"):
                seen.add(key)
                insights.append(r)
        if len(insights) >= max_insights:
            break

    return insights[:max_insights]


# ── LLM Inference ────────────────────────────────────────────────────────

def build_analysis_prompt(ticker: str, info: dict, insights: list, lang: str) -> str:
    """Build a structured prompt for the LLM."""
    insight_text = ""
    for i, ins in enumerate(insights, 1):
        title = ins.get("title", "Unknown")
        text = ins.get("text", "")[:500].strip()
        insight_text += f"\n[{i}] From \"{title}\":\n{text}\n"

    if lang == "zh-CN":
        role = "你是一位拥有110+本交易投资书籍知识（包括格雷厄姆的《聪明的投资者》、欧奈尔的CAN SLIM、《市场奇才》系列等）的投资分析师。"
        task_verdict = "结论：买入 / 卖出 / 持有 / 减仓 / 加仓"
        task_confidence = "信心：高 / 中 / 低"
        task_reason = "关键理由：一句话总结"
        task_bull = "- 看涨逻辑（基于图书馆知识）："
        task_bear = "- 看跌逻辑（基于图书馆知识）："
        task_action = "具体建议："
        task_stop = "建议止损/目标位（如适用）："
    else:
        role = "You are an investment analyst with knowledge from 110+ trading books including Graham's Intelligent Investor, O'Neil's CAN SLIM, Market Wizards, and technical analysis classics."
        task_verdict = "**Verdict:** BUY / SELL / HOLD / TRIM / ACCUMULATE"
        task_confidence = "**Confidence:** High / Moderate / Low"
        task_reason = "**Key Reason:** One sentence summary"
        task_bull = "- Bull case (library-backed):"
        task_bear = "- Bear case (library-backed):"
        task_action = "- Specific recommendation:"
        task_stop = "- Suggested stop/target (if applicable):"

    prompt = f"""<start_of_turn>user
{role}

Analyze this stock/ETF and provide a structured verdict.

## TICKER: {ticker}
- Name: {info.get('name', 'N/A')}
- Type: {info.get('instrument', 'N/A')}
- Current Price: ${info.get('price', '?')}
- 52-Week Range: ${info.get('low_52w', '?')} - ${info.get('high_52w', '?')}
- 1-Year Return: {info.get('return_1yr', '?')}
- 3-Month Change: {info.get('return_3mo', '?')}
- 20-Day MA: ${info.get('ma20', '?')}
- Distance from 3-Month High: {info.get('from_3mo_high', '?')}

## LIBRARY INSIGHTS (from books)
{insight_text}

## TASK
Provide a concise analysis in this exact format:

{task_verdict}
{task_confidence}
{task_reason}

**Analysis:**
{task_bull}
{task_bear}

**Action:**
{task_action}
{task_stop}<end_of_turn>
<start_of_turn>model
"""
    return prompt


_llm_cache = {}


def run_llm(prompt: str, config: dict) -> str:
    """Run local LLM inference via llama-cpp-python (cached model instance)."""
    global _llm_cache
    model_path = os.path.expanduser(config["model"]["path"])

    cache_key = model_path
    if cache_key not in _llm_cache:
        from llama_cpp import Llama
        _llm_cache[cache_key] = Llama(
            model_path=model_path,
            n_ctx=config["model"].get("context", 2048),
            n_gpu_layers=config["model"].get("gpu_layers", 0),
            verbose=False,
        )
    llm = _llm_cache[cache_key]

    out = llm(
        prompt,
        max_tokens=config["model"].get("max_tokens", 400),
        temperature=config["model"].get("temperature", 0.2),
        stop=["<end_of_turn>", "<start_of_turn>"],
    )
    return out["choices"][0]["text"].strip()


# ── Confidence Calibration ───────────────────────────────────────────────

def calibrate_confidence(verdict: str, raw_confidence: str, ticker_type: str) -> int:
    """Map LLM confidence to calibrated percentage."""
    base = {"High": 85, "Moderate": 65, "Low": 45}.get(raw_confidence, 50)
    adjustments = {
        "etf": +10,
        "commodity": +5,
        "stock": 0,
        "bank": 0,
        "tech_turnaround": -5,
        "international": -5,
        "pre_ipo": -15,
    }
    adj = adjustments.get(ticker_type, 0)
    return max(20, min(95, base + adj))


def parse_verdict(text: str) -> tuple:
    """Parse LLM output to extract verdict and confidence."""
    verdict = "HOLD"
    confidence_raw = "Moderate"
    for line in text.split("\n"):
        stripped = line.strip()
        if "Verdict:" in stripped or "结论：" in stripped:
            v = stripped.split(":")[-1].strip().upper()
            for vv in ["BUY", "SELL", "HOLD", "TRIM", "ACCUMULATE", "买入", "卖出", "持有", "减仓", "加仓"]:
                if vv in v:
                    mapping = {"买入": "BUY", "卖出": "SELL", "持有": "HOLD", "减仓": "TRIM", "加仓": "ACCUMULATE"}
                    verdict = mapping.get(vv, vv)
                    break
        if "Confidence:" in stripped or "信心：" in stripped:
            c = stripped.split(":")[-1].strip().upper()
            for cc in ["HIGH", "MODERATE", "LOW", "高", "中", "低"]:
                if cc in c:
                    mapping = {"高": "High", "中": "Moderate", "低": "Low"}
                    confidence_raw = mapping.get(cc, cc.capitalize())
                    break
    return verdict, confidence_raw


# ── Reporting ────────────────────────────────────────────────────────────

def print_progress(msg: str, quiet: bool = False):
    if not quiet:
        print(msg)


def print_report(results: list, lang: str, quiet: bool = False):
    """Print formatted report to stdout."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    title = "📊 Investment Analysis Report" if lang == "en" else "📊 投资分析报告"
    tz = "GMT+8"

    if not quiet:
        print(f"\n{'='*70}")
        print(f"{title}")
        print(f"   {ts} {tz}")
        print(f"{'='*70}\n")

        # Summary table
        h_ticker = "Ticker" if lang == "en" else "标的"
        h_type = "Type" if lang == "en" else "类型"
        h_price = "Price" if lang == "en" else "价格"
        h_verdict = "Verdict" if lang == "en" else "结论"
        h_conf = "Confidence" if lang == "en" else "信心"

        print(f"{h_ticker:<8} {h_type:<18} {h_price:<10} {h_verdict:<14} {h_conf:<12}")
        print("-" * 62)
        for r in results:
            p = f"${r['info'].get('price','?'):.2f}"
            conf = f"{r['confidence']}%"
            emoji = {"BUY": "🟢", "ACCUMULATE": "🟢", "HOLD": "🟡", "TRIM": "🟡", "SELL": "🔴"}.get(r['verdict'], "⚪")
            print(f"{r['ticker']:<8} {r['type']:<18} {p:<10} {emoji} {r['verdict']:<10} {conf:<12}")
        print("-" * 62)
        print()

    # Detailed analysis
    for r in results:
        if not quiet:
            print(f"\n{'─'*70}")
            print(f"  {r['ticker']} — {r['info'].get('name', '')}")
            print(f"{'─'*70}")
            print()
            print(f"  Price: ${r['info'].get('price','?'):.2f}  |  52wk: ${r['info'].get('low_52w','?')} - ${r['info'].get('high_52w','?')}")
            print(f"  1yr: {r['info'].get('return_1yr','?')}  |  3mo: {r['info'].get('return_3mo','?')}  |  20d MA: ${r['info'].get('ma20','?')}")
            print()
        print(r['analysis_text'])
        print()

    # Portfolio view
    if not quiet:
        total_conf = sum(r['confidence'] for r in results)
        pv_title = "Portfolio View" if lang == "en" else "组合全景"
        print(f"{'='*70}")
        print(f"  🏋️  {pv_title}")
        print(f"{'='*70}")
        for r in results:
            emoji = {"BUY": "🟢", "ACCUMULATE": "🟢", "HOLD": "🟡", "TRIM": "🟡", "SELL": "🔴"}.get(r['verdict'], "⚪")
            weight = r['confidence'] / total_conf * 100 if total_conf else 0
            print(f"  {emoji} {r['ticker']:<8} {r['verdict']:<14} {r['confidence']:>3d}%  (suggested {weight:4.0f}% of this batch)")
        print()


# ── Main ─────────────────────────────────────────────────────────────────

def main():
    parser = build_parser()
    args = parser.parse_args()

    # Parse tickers (comma or space separated)
    tickers = parse_ticker_arg(args.tickers)
    if not tickers:
        parser.error("At least one ticker required")

    # Load config + merge CLI overrides
    cfg = load_config()
    cli_overrides = {
        "model_path": args.model,
        "gpu_layers": 0 if args.cpu else args.gpu_layers,
        "context": args.context,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "lang": args.lang,
        "pdf": args.pdf,
    }
    cfg = merge_config(cli_overrides, cfg)

    quiet = args.quiet
    lang = cfg["output"].get("lang", "en")

    model_path = os.path.expanduser(cfg["model"]["path"])
    gpu_info = f"GPU layers: {cfg['model']['gpu_layers']}" if cfg['model']['gpu_layers'] != 0 else "CPU only"
    print_progress(f"⚙️  Model: {model_path} | {gpu_info} | ctx: {cfg['model']['context']}", quiet)

    results = []
    for ticker in tickers:
        if not quiet:
            print(f"\n{'='*60}")
            print(f"🔍 {ticker}...")
            print(f"{'='*60}")

        # Step 1: Market data
        print_progress(f"  📡 Fetching market data...", quiet)
        info = fetch_market_data(ticker, cfg["market"]["user_agent"], cfg["market"]["timeout"])
        print_progress(f"     Price: ${info.get('price')} | 1yr: {info.get('return_1yr')}", quiet)

        # Step 2: Detect type
        ticker_type = detect_ticker_type(ticker, info)
        print_progress(f"     Type: {ticker_type}", quiet)

        # Step 3: RAG insights
        print_progress(f"  📚 Querying RAG...", quiet)
        insights = get_rag_insights(ticker_type, cfg)
        print_progress(f"     Got {len(insights)} relevant passages", quiet)

        # Step 4: LLM synthesis
        print_progress(f"  🧠 Running LLM...", quiet)
        prompt = build_analysis_prompt(ticker, info, insights, lang)
        analysis = run_llm(prompt, cfg)
        print_progress(f"     ✓ Complete", quiet)

        # Step 5: Parse
        verdict, confidence_raw = parse_verdict(analysis)
        confidence = calibrate_confidence(verdict, confidence_raw, ticker_type)

        results.append({
            "ticker": ticker,
            "type": ticker_type,
            "info": info,
            "insights": insights,
            "analysis_text": analysis,
            "verdict": verdict,
            "confidence": confidence,
        })

    # Report
    print_report(results, lang, quiet)

    # PDF generation (optional)
    if cfg["output"].get("pdf"):
        _generate_pdf(results, cfg, lang)


def _generate_pdf(results: list, cfg: dict, lang: str):
    """Generate PDF report. Requires weasyprint."""
    try:
        from weasyprint import HTML
    except ImportError:
        print("⚠️  weasyprint not installed. Install with: pip3 install weasyprint")
        return

    pdf_dir = Path(os.path.expanduser(cfg["output"]["pdf_dir"]))
    pdf_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    name = f"分析报告_{ts}.pdf" if lang == "zh-CN" else f"analysis_report_{ts}.pdf"
    pdf_path = pdf_dir / name

    # Simple HTML generation
    html = "<html><head><meta charset='utf-8'><style>"
    html += "body{font-family:sans-serif;margin:2cm;font-size:11pt;line-height:1.6}"
    html += "h2{color:#1a1a2e;border-bottom:2px solid #e94560;padding-bottom:4px}"
    html += "table{width:100%;border-collapse:collapse;margin:10px 0}"
    html += "th{background:#16213e;color:#fff;padding:6px 10px;text-align:left}"
    html += "td{border:1px solid #ddd;padding:5px 10px}"
    html += "tr:nth-child(even){background:#f8f8f8}"
    html += "</style></head><body>"
    html += f"<h1>{'📊 投资分析报告' if lang == 'zh-CN' else '📊 Investment Analysis Report'}</h1>"
    html += f"<p>{datetime.now().strftime('%Y-%m-%d %H:%M')} GMT+8</p>"

    # Summary table
    html += "<table><tr><th>Ticker</th><th>Type</th><th>Price</th><th>Verdict</th><th>Confidence</th></tr>"
    for r in results:
        p = f"${r['info'].get('price','?'):.2f}"
        html += f"<tr><td><b>{r['ticker']}</b></td><td>{r['type']}</td><td>{p}</td><td>{r['verdict']}</td><td>{r['confidence']}%</td></tr>"
    html += "</table>"

    # Detail per ticker
    for r in results:
        html += f"<h2>{r['ticker']} — {r['info'].get('name','')}</h2>"
        html += f"<p>Price: ${r['info'].get('price','?'):.2f} | 52wk: ${r['info'].get('low_52w','?')} - ${r['info'].get('high_52w','?')}</p>"
        html += f"<p>1yr: {r['info'].get('return_1yr','?')} | 3mo: {r['info'].get('return_3mo','?')} | 20d MA: ${r['info'].get('ma20','?')}</p>"
        html += f"<pre style='white-space:pre-wrap;font-family:sans-serif'>{r['analysis_text']}</pre>"

    html += "</body></html>"

    HTML(string=html).write_pdf(str(pdf_path))
    print(f"📄 PDF: {pdf_path}")


if __name__ == "__main__":
    main()
