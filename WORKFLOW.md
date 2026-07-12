# Investment Analysis Workflow

How this project combines RAG + live market data for ticker analysis.

## Quick Start

```bash
# 1. Query the RAG for relevant book wisdom
python3 query_rag.py "value investing margin of safety intrinsic value" --top-k 3

# 2. Pull live market data
curl -s -H "User-Agent: Mozilla/5.0" \
  "https://query1.finance.yahoo.com/v8/finance/chart/TICKER?range=1mo&interval=1d"

# 3. Synthesize: merge book insights + market data into verdict
```

## Ticker Query Templates

| Ticker Type | What to Ask |
|-------------|-------------|
| Value stock | Margin of safety, intrinsic value, P/E, book value |
| Growth stock | CAN SLIM, momentum, breakout, earnings acceleration |
| Turnaround | Deep value, distressed, recovery, competitive position |
| Dividend | Dividend strategy, income portfolio, defensive investing |
| Sector ETF | Sector allocation, passive investing, diversification |
| Pre-IPO/Private | IPO risks, liquidity, venture allocation |

## Workflow Diagram

```
Ticker → Market Data (Yahoo) ─┐
                              ├→ Synthesis → Verdict + Confidence
         RAG (library) ───────┘
```

## Confidence Levels

- **High (80-90%)**: ETFs, diversified, strong data alignment
- **Moderate (60-75%)**: Individual stocks, clear trend, understandable thesis
- **Low (40-55%)**: Turnarounds, speculative, illiquid
- **Speculative (<40%)**: Pre-IPO, crypto, binaries
