#!/usr/bin/env python3
"""
Trading Library RAG — Orchestrator (Layer 2)
Synthesis engine that combines RAG results + market data → investment verdicts.
Uses local LLM (Gemma 4B) for reasoning.

Usage:
  python3 analyze.py INTC BAC SPYD
  python3 analyze.py IAU --report --lang zh-CN
"""

import argparse
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from datetime import datetime, timezone

PROJECT_DIR = Path.home() / "Documents/trading-library-rag"
RAG_SCRIPT = PROJECT_DIR / "query_rag.py"
MODEL_PATH = os.path.expanduser("~/Documents/llama-cpp-models/gemma-4-E4B-it-Q4_K_M.gguf")
LLAMA_CPP = "/home/linuxbrew/.linuxbrew/bin/llama-cli"

# ── Step 1: Market Data ────────────────────────────────────────────────

def fetch_market_data(ticker: str) -> dict:
    """Fetch live market data from Yahoo Finance."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=1y&interval=1d"
    result = subprocess.run(
        ["curl", "-s", "-H", "User-Agent: Mozilla/5.0", url],
        capture_output=True, text=True, timeout=15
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
        ["curl", "-s", "-H", "User-Agent: Mozilla/5.0", url3],
        capture_output=True, text=True, timeout=15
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


# ── Step 2: RAG Queries ────────────────────────────────────────────────

def query_rag(query: str, top_k: int = 3) -> list:
    """Run a RAG query and return structured results."""
    result = subprocess.run(
        [sys.executable, str(RAG_SCRIPT), query, "--top-k", str(top_k)],
        capture_output=True, text=True, timeout=60
    )
    # Parse the output — we want the chunk texts, titles, sources, scores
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
        elif line.strip() == "    ...":
            pass
    if current:
        chunks.append(current)
    return chunks


def get_rag_insights(ticker: str, ticker_type: str, info: dict) -> list:
    """Select appropriate RAG queries based on ticker type."""
    queries = []
    name_lower = info.get("name", "").lower()
    ticker_lower = ticker.lower()

    if ticker_type == "etf":
        if "dividend" in name_lower or "high" in name_lower:
            queries = [
                "dividend investing high dividend yield ETF income portfolio strategy",
                "dividend growth investing dividend aristocrats quality dividend strategy",
                "value investing defensive portfolio buy and hold strategy",
            ]
        elif "gold" in name_lower or "precious" in name_lower:
            queries = [
                "gold precious metals commodity investing inflation hedge gold ETF",
                "commodity trading trends analysis investing in gold",
            ]
        else:
            queries = [
                "ETF investing sector allocation passive investing SPDR",
                "index fund investing diversification portfolio management",
            ]
    elif ticker_type == "bank":
        queries = [
            "banking stocks analysis large bank financial sector value investing",
            "interest rates bank profitability net interest margin investing",
            "value investing financial stocks Graham approach",
        ]
    elif ticker_type == "tech_turnaround":
        queries = [
            "technology turnaround stocks distressed investing recovery",
            "trailing stop loss protecting profits momentum trading",
            "growth stocks valuation earnings momentum CAN SLIM",
        ]
    elif ticker_type == "pre_ipo":
        queries = [
            "IPO analysis pre-IPO investing private company risks liquidity",
            "venture capital investing speculative high risk high reward",
        ]
    elif ticker_type == "international":
        queries = [
            "international investing diversified global stocks ADR analysis",
            "foreign stock investing currency risk international diversification",
        ]
    else:
        queries = [
            "value investing margin of safety intrinsic value stock analysis",
            "buy sell hold decision framework exit criteria risk management",
            "stock analysis fundamentals competitive position earnings",
        ]

    insights = []
    seen = set()
    for q in queries:
        results = query_rag(q, top_k=2)
        for r in results:
            key = (r.get("title", ""), r.get("text", "")[:100])
            if key not in seen and r.get("text"):
                seen.add(key)
                insights.append(r)

    return insights[:6]  # keep top unique insights


# ── Step 3: Build Prompt + Run LLM ────────────────────────────────────

def build_analysis_prompt(ticker: str, info: dict, insights: list) -> str:
    """Build prompt for the LLM analysis."""
    insight_text = ""
    for i, ins in enumerate(insights[:4], 1):
        title = ins.get("title", "Unknown")
        text = ins.get("text", "")[:500].strip()
        insight_text += f"\n[{i}] From \"{title}\":\n{text}\n"

    prompt = f"""<start_of_turn>user
You are an investment analyst with knowledge from 110+ trading books including Graham's Intelligent Investor, O'Neil's CAN SLIM, Market Wizards, and technical analysis classics.

Analyze this stock/ETF and provide a structured verdict.

## TICKER: {ticker}
- Name: {info.get('name', 'N/A')}
- Type: {info.get('instrument', 'N/A')}
- Current Price: ${info.get('price', '?')}
- 52-Week Range: ${info.get('low_52w', '?')} - ${info.get('high_52w', '?')}
- 1-Year Return: {info.get('return_1yr', '?')}
- 3-Month Change: {info.get('return_3mo', '?')}
- 3-Month High: ${info.get('high_3mo', '?')} | Distance from High: {info.get('from_3mo_high', '?')}
- 20-Day MA: ${info.get('ma20', '?')}
- Avg Volume (20d): {info.get('avg_vol_20d', '?')}

## LIBRARY INSIGHTS (from books)
{insight_text}

## TASK
Provide a concise analysis in this exact format:

**Verdict:** BUY / HOLD / SELL / TRIM / ACCUMULATE
**Confidence:** High / Moderate / Low
**Key Reason:** One sentence summary

**Analysis:**
- Bull case (library-backed):
- Bear case (library-backed):

**Action:**
- Specific recommendation:
- Suggested stop/target (if applicable):<end_of_turn>
<start_of_turn>model
"""
    return prompt


def run_llm(prompt: str) -> str:
    """Run local LLM inference via llama-cpp-python."""
    from llama_cpp import Llama
    llm = Llama(
        model_path=MODEL_PATH,
        n_ctx=2048,
        n_gpu_layers=-1,
        verbose=False
    )
    out = llm(
        prompt,
        max_tokens=400,
        temperature=0.2,
        stop=["<end_of_turn>", "<start_of_turn>"],
    )
    return out["choices"][0]["text"].strip()


# ── Confidence Calibration ─────────────────────────────────────────────

def calibrate_confidence(verdict: str, raw_confidence: str, ticker_type: str) -> tuple:
    """Map raw confidence to calibrated percentage."""
    base = {"High": 85, "Moderate": 65, "Low": 45}.get(raw_confidence, 50)
    # Type-based adjustments
    if ticker_type == "etf":
        base = min(base + 10, 95)
    elif ticker_type == "pre_ipo":
        base = max(base - 15, 30)
    elif ticker_type == "tech_turnaround":
        base = max(base - 5, 35)
    return base


# ── Main Orchestrator ──────────────────────────────────────────────────

def analyze_ticker(ticker: str, ticker_type: str = "auto") -> dict:
    """Full analysis pipeline for one ticker."""
    print(f"\n{'='*60}")
    print(f"🔍 Analyzing {ticker}...")
    print(f"{'='*60}")

    # Step 1: Market data
    print(f"  📡 Fetching market data...")
    info = fetch_market_data(ticker)
    print(f"     Price: ${info.get('price')} | 1yr: {info.get('return_1yr')}")

    # Auto-detect type
    if ticker_type == "auto":
        name = info.get("name", "").lower()
        inst = info.get("instrument", "")
        name_lower = name
        ticker_lower = ticker.lower()

        # Check specific tickers first (before generic ETF/stock logic)
        if "space" in name_lower or "exploration" in name_lower:
            ticker_type = "pre_ipo"
        elif ticker_lower in ("intc", "amd", "nvda", "qcom"):
            ticker_type = "tech_turnaround"
        elif ticker_lower in ("bac", "c", "jpm", "wfc", "hsbc"):
            ticker_type = "bank"
        elif ticker_lower in ("baba", "tcehy", "nio", "jd"):
            ticker_type = "international"
        elif inst == "ETF":
            if any(w in name_lower for w in ["gold", "silver", "precious"]):
                ticker_type = "commodity"
            else:
                ticker_type = "etf"
        else:
            ticker_type = "stock"

    # Step 2: RAG insights
    print(f"  📚 Querying RAG ({ticker_type})...")
    insights = get_rag_insights(ticker, ticker_type, info)
    print(f"     Got {len(insights)} relevant passages")

    # Step 3: LLM synthesis
    print(f"  🧠 Running LLM analysis...")
    prompt = build_analysis_prompt(ticker, info, insights)
    analysis = run_llm(prompt)
    print(f"     ✓ Analysis complete")

    # Step 4: Parse verdict
    verdict = "HOLD"
    confidence_raw = "Moderate"
    for line in analysis.split("\n"):
        if "Verdict:" in line:
            v = line.split("Verdict:")[-1].strip().upper()
            for vv in ["BUY", "SELL", "HOLD", "TRIM", "ACCUMULATE"]:
                if vv in v:
                    verdict = vv
                    break
        if "Confidence:" in line:
            c = line.split("Confidence:")[-1].strip().upper()
            for cc in ["HIGH", "MODERATE", "LOW"]:
                if cc in c:
                    confidence_raw = cc.capitalize()
                    break

    confidence = calibrate_confidence(verdict, confidence_raw, ticker_type)

    return {
        "ticker": ticker,
        "type": ticker_type,
        "info": info,
        "insights": insights,
        "analysis_text": analysis,
        "verdict": verdict,
        "confidence": confidence,
    }


def print_report(results: list):
    """Print formatted report to stdout."""
    print(f"\n{'='*70}")
    print(f"📊 投资分析报告 | Investment Analysis Report")
    print(f"   {datetime.now().strftime('%Y-%m-%d %H:%M')} GMT+8")
    print(f"{'='*70}\n")

    # Summary table
    print(f"{'Ticker':<8} {'Type':<18} {'Price':<10} {'Verdict':<14} {'Confidence':<12}")
    print("-" * 62)
    for r in results:
        p = f"${r['info'].get('price','?')}"
        conf = f"{r['confidence']}%"
        emoji = {"BUY": "🟢", "ACCUMULATE": "🟢", "HOLD": "🟡", "TRIM": "🟡", "SELL": "🔴"}.get(r['verdict'], "⚪")
        print(f"{r['ticker']:<8} {r['type']:<18} {p:<10} {emoji} {r['verdict']:<10} {conf:<12}")
    print("-" * 62)
    print()

    # Detailed analysis
    for r in results:
        print(f"\n{'─'*70}")
        print(f"  {r['ticker']} — {r['info'].get('name', '')}")
        print(f"{'─'*70}")
        print()
        print(f"  Price: ${r['info'].get('price','?')}  |  52wk: ${r['info'].get('low_52w','?')} - ${r['info'].get('high_52w','?')}")
        print(f"  1yr: {r['info'].get('return_1yr','?')}  |  3mo: {r['info'].get('return_3mo','?')}  |  20d MA: ${r['info'].get('ma20','?')}")
        print()
        print(r['analysis_text'])
        print()

    # Portfolio view
    print(f"\n{'='*70}")
    print(f"  🏋️  Portfolio View")
    print(f"{'='*70}")
    total_conf = sum(r['confidence'] for r in results)
    for r in results:
        emoji = {"BUY": "🟢", "ACCUMULATE": "🟢", "HOLD": "🟡", "TRIM": "🟡", "SELL": "🔴"}.get(r['verdict'], "⚪")
        weight = r['confidence'] / total_conf * 100 if total_conf else 0
        print(f"  {emoji} {r['ticker']:<8} {r['verdict']:<14} {r['confidence']:>3d}%  (suggested {weight:4.0f}% of this batch)")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trading Library RAG Analysis")
    parser.add_argument("tickers", nargs="+", help="Ticker symbols to analyze")
    parser.add_argument("--report", action="store_true", help="Generate PDF report")
    parser.add_argument("--lang", default="en", choices=["en", "zh-CN"], help="Report language")
    args = parser.parse_args()

    results = []
    for ticker in args.tickers:
        result = analyze_ticker(ticker.upper())
        results.append(result)

    print_report(results)
