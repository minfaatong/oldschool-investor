# Oldschool Investor — Agent Context

## What is this?

A local vector search database over 110+ trading and investment ebooks, with a two-layer analysis pipeline for generating investment verdicts.

## Quick Install

```bash
curl -sSL https://raw.githubusercontent.com/minfaatong/oldschool-investor/main/install.sh | bash
# Preview: add --dryrun flag
```

See [README.md](README.md) for manual setup and full usage.

## Project Location

- **Root:** `/home/ngcheewei/Documents/trading-library-rag/`
- **Vector DB:** `./ebooks_rag_db/` (ChromaDB)
- **Config:** `./config.yaml`
- **Default model:** `~/Documents/llama-cpp-models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf`

## Layer 1 — Tooling (Static)

```python
# Direct RAG query from code
import chromadb
from sentence_transformers import SentenceTransformer

db = chromadb.PersistentClient("/home/ngcheewei/Documents/trading-library-rag/ebooks_rag_db")
col = db.get_collection("ebooks")
model = SentenceTransformer("all-MiniLM-L6-v2")

results = col.query(
    query_embeddings=model.encode(["your question"]).tolist(),
    n_results=5
)
```

```bash
# CLI
python3 /home/ngcheewei/Documents/trading-library-rag/query_rag.py "your question" --top-k 3
```

## Layer 2 — Analysis Pipeline (AI-powered)

### CLI (local models)

```bash
# One command: market data → RAG → local LLM → verdict
python3 /home/ngcheewei/Documents/trading-library-rag/analyze.py TICKERS...

# Examples
python3 analyze.py SCHD BAC SPYD
python3 analyze.py INTC,IAU --lang zh-CN
python3 analyze.py AAPL --model ~/models/gguf --cpu
```

### Web UI (local + cloud)

```bash
# Start the web interface on http://localhost:7376
python3 /home/ngcheewei/Documents/trading-library-rag/web/app.py
```

The web UI supports **both local GGUF models and cloud APIs** (DeepSeek, OpenAI, compatible).
Configure in Settings panel — URL, API key, model name.
Settings persist in `config.yaml`.

**Features:**
- Ticker input with ①②③ step guidance
- Markdown-rendered analysis with verdict/confidence badges
- Ticker auto-highlight (34 known symbols)
- Full i18n — switch EN / 中文, saved per session
- Search tab for direct RAG queries over the library
- History tab with click-to-view and PDF export
- PDF export renders markdown via weasyprint (server-side)

### Auto-detected ticker types

| Ticker | Detects As | Example Matches |
|--------|-----------|-----------------|
| ETF | `etf` | SCHD, SPYD, VOO, VTI |
| Bank | `bank` | BAC, JPM, WFC, HSBC, GS |
| Gold/precious | `commodity` | IAU, GLD, SLV |
| Tech turnaround | `tech_turnaround` | INTC, AMD, NVDA, QCOM |
| SpaceX | `pre_ipo` | SPCX |
| International | `international` | BABA, TCEHY |
| Other stocks | `stock` | AAPL, MSFT, AMZN |

## Coverage

| Category | Count | Examples |
|----------|-------|---------|
| Value investing | 10+ | Intelligent Investor, Warren Buffett Way |
| Technical analysis | 20+ | Murphy, Bulkowski, Nison candlestick series |
| Trading psychology | 10+ | Mark Douglas, Trading in the Zone |
| Trading systems | 15+ | Turtle Trading, Trend Following, Elder |
| Market Wizards | 4 | Market Wizards, New Market Wizards |
| Forex | 20+ | Naked Forex, Currency Trading |
| Behavioral finance | 5 | Fooled by Randomness, Irrational Exuberance |
| Finance stories | 10+ | Liar's Poker, The Big Short, Flash Boys |

## Default LLM Model

**Qwen2.5-1.5B (Q4_K_M)** — runs on CPU, 1.9GB RAM, ~55s/ticker, 85% avg confidence.

Alternatives in `~/Documents/llama-cpp-models/`:
- `Phi-4-mini-instruct-Q4_K_M.gguf` — GPU, 4GB, 88s, 65%
- `gemma-4-E4B-it-Q4_K_M.gguf` — GPU, 7.3GB, 100s, 72%

Swap via `config.yaml` or `--model` / `--cpu` / `--gpu-layers` CLI flags.

## Known Gaps

17 files with no extractable text (scanned PDFs / DRM'd MOBIs):
- Common Stocks and Uncommon Profits (2003), Option Volatility & Pricing (1994),
  Technical Analysis of the Financial Markets (1999), The Candlestick Course (2003),
  Technical Analysis Explained 4th ed (2002), The Five Rules for Successful Stock Investing (2004),
  Mastering the Trade 1st ed (2006), Millionaire Traders (2007),
  Japanese Candlestick Charting Techniques 2nd ed (2001), The Handbook of Technical Analysis (2016),
  The Blind Side (2007), Moneyball (2004), A Random Walk 10th ed (2012),
  How to Make Money in Stocks 4th ed (2009), Technical Analysis of Stock Trends Explained (2013),
  University of Berkshire Hathaway (2017), The Intelligent Investor (2003)

## Maintenance

```bash
# Re-index (new/changed books only — deduplicated by hash)
python3 ingest_ebooks.py

# Re-run benchmark after model changes
python3 benchmark_models.py
```
