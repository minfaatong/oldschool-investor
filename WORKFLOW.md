# Investment Analysis Workflow

How the two-layer RAG analysis system works.

## Layer 1 — Tools (Static, No AI)

```bash
# Build the index (one-time, or re-index new books)
python3 ingest_ebooks.py

# Query the index directly
python3 query_rag.py "trailing stop loss protecting profits" --top-k 3
```

## Layer 2 — Orchestrated Analysis (AI-powered)

```bash
# Full pipeline: market data + RAG + LLM → verdict (local model)
python3 analyze.py TICKER1 TICKER2 ...

# Or via web UI with cloud API (DeepSeek/OpenAI/compatible)
# Start server → http://localhost:7376
python3 web/app.py
```

The orchestrator (`analyze.py` or `web/app.py`) does:

```
TICKER
  │
  ├─ 1. Fetch market data (Yahoo Finance)
  │     → price, 52wk range, returns, MA20, volume
  │
  ├─ 2. Auto-detect ticker type
  │     → etf | bank | commodity | tech_turnaround | pre_ipo | stock
  │
  ├─ 3. Query RAG with type-specific prompts
  │     → 2-4 queries × top-k results = up to 6 relevant passages
  │
  ├─ 4. Build structured prompt → local LLM (Qwen/Phi/Gemma)
  │     → Structured verdict: BUY / SELL / HOLD / TRIM / ACCUMULATE
  │
  └─ 5. Output report
        → Summary table + detailed analysis + portfolio view
```

## Ticker Query Templates

| Ticker Type | What the RAG Searches For |
|-------------|---------------------------|
| stock | Margin of safety, intrinsic value, fundamentals, risk management |
| etf | Dividend income, quality screening, passive investing |
| bank | Net interest margin, financial sector, bank profitability |
| commodity | Gold, precious metals, inflation hedge, physical commodity ETFs |
| tech_turnaround | Distressed recovery, CAN SLIM, momentum, trailing stops |
| pre_ipo | IPO risks, liquidity, venture allocation, speculative investing |
| international | ADR analysis, currency risk, global diversification |

## Confidence Calibration

| Confidence | Meaning | When to Use |
|-----------|---------|-------------|
| 80-90% | High conviction | ETFs, broad indices, diversified with strong data |
| 60-75% | Moderate | Individual stocks with clear trend, understandable thesis |
| 40-55% | Low | Turnarounds, speculative, illiquid, narrative-driven |
| <40% | Speculative | Pre-IPO, crypto, binary event plays |

Type-based adjustments: ETFs get +10%, pre-IPO gets -15%.

## Config

Edit `config.yaml` to change:

- `model.path` — GGUF model file (default: Qwen2.5-1.5B)
- `model.gpu_layers` — -1 (GPU), 0 (CPU)
- `model.api_url` — cloud API base URL (e.g. `https://api.deepseek.com/v1`)
- `model.api_key` — cloud API key
- `model.api_model` — cloud model name
- `output.lang` — "en" or "zh-CN"
- All overridable via CLI flags or web UI settings panel

### Cloud API vs Local

| Mode | Setup | Speed | Privacy | Cost |
|------|-------|-------|---------|------|
| Local (Qwen2.5) | Download GGUF | ~55s/ticker | ✅ Full | Free |
| Cloud (DeepSeek) | API key only | ~10s/ticker | Shared | ~$0.01/call |

## Model Benchmarks

```
Qwen2.5-1.5B   55s  | 1.9GB | 85%  🏆 Default (CPU, best value)
Phi-4-mini     88s  | 4.0GB | 65%      (GPU)
Gemma 4B      100s  | 7.3GB | 72%      (GPU)
```

Run `python3 benchmark_models.py` to regenerate.
