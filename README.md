# 📚 Oldschool Investor

A local, fully offline RAG system over 110+ trading and investment ebooks, with a two-layer architecture for automated investment analysis.

## Architecture

```
Layer 1: Tools (Static)
  ingest_ebooks.py   → Build ChromaDB index from ebooks
  query_rag.py       → Semantic search over 115K chunks
  → No AI required. Pure tooling.

Layer 2: Analysis (AI-powered)
  analyze.py         → Orchestrator: market data + RAG → LLM → verdict
  config.yaml        → Model selection, output config
  benchmark*.py      → Model quality/speed comparison
  → Requires a local GGUF model (default: Qwen2.5-1.5B, CPU-friendly)
```

## Quick Start

### One-curl install

```bash
curl -sSL https://raw.githubusercontent.com/minfaatong/oldschool-investor/main/install.sh | bash
```

Or preview first:

```bash
curl -sSL https://raw.githubusercontent.com/minfaatong/oldschool-investor/main/install.sh | bash -s -- --dryrun
```

The script handles: Python check, repo clone, pip deps, model download (~1.1 GB), default config.

### Manual setup

```bash
git clone https://github.com/minfaatong/oldschool-investor.git
cd oldschool-investor
pip install -r requirements.txt  # or install deps individually
# Download a GGUF model and point config.yaml at it
```

### Usage

```bash
# Web UI (with cloud API or local model)
python3 web/app.py
# → http://localhost:7376

# CLI analysis (local model only)
python3 analyze.py SCHD
python3 analyze.py "SCHD BAC SPYD"
python3 analyze.py SCHD --lang zh-CN
python3 analyze.py AAPL --model ~/models/phi-4-mini.gguf --gpu-layers -1 -q
```

## Stats

| Metric | Value |
|--------|-------|
| Books indexed | 110 |
| Total chunks | 115,249 |
| Chunk size | 1,000 chars (200 overlap) |
| Embedding | all-MiniLM-L6-v2 (384-dim) |
| Vector DB | ~1.1 GB |

## Model Options

| Model | Size | Run on | Time/ticker | RAM | Avg Quality |
|-------|------|--------|-------------|-----|-------------|
| **Qwen2.5-1.5B** 🏆 | 1.1 GB | CPU | ~55s | 1.9 GB | 85% |
| Phi-4-mini 3.8B | 2.3 GB | GPU | ~88s | 4.0 GB | 65% |
| Gemma 4B | 4.7 GB | GPU | ~100s | 7.3 GB | 72% |

**Default:** Qwen2.5-1.5B (Q4_K_M) — best quality-per-resource, runs CPU-only.
Set via `config.yaml` or `--model` / `--gpu-layers` / `--cpu`.

## Web UI

A Flask-based web interface with markdown-rendered analysis output, full i18n (EN/中文), and PDF export. Supports both local GGUF models and cloud APIs (DeepSeek, OpenAI, compatible).

```bash
# After running install.sh or manual setup:
cd oldschool-investor && python3 web/app.py
# → http://localhost:7376
```

Supports both local GGUF models and cloud API backends (DeepSeek, OpenAI, compatible).
Language setting persists across sessions via `config.yaml`.

## Project Structure

```
trading-library-rag/
├── README.md              ← this file
├── AGENTS.md              ← agent context for OpenClaw
├── WORKFLOW.md            ← investment analysis methodology
├── config.yaml            ← active configuration
├── config.default.yaml    ← reference config template
├── ingest_ebooks.py       ← Layer 1: ingestion pipeline
├── query_rag.py           ← Layer 1: CLI search tool
├── analyze.py             ← Layer 2: orchestrator (RAG + LLM)
├── benchmark_models.py    ← model comparison benchmark
├── benchmark_results.json ← latest benchmark data
├── ebooks_rag_db/         ← ChromaDB (1.1 GB, gitignored)
├── ebooks_extracted/      ← dedup cache (gitignored)
├── web/                   ← Flask web app
│   ├── app.py             ← backend API + PDF generation
│   ├── templates/index.html ← single-page UI with embedded JS/CSS
│   ├── static/style.css   ← (empty, styles in HTML)
│   └── data/              ← history, logs, generated PDFs
└── reports/               ← CLI-generated PDFs (gitignored)
```

## Source

Ebooks live at `/home/ngcheewei/Documents/ebooks/`. The RAG index is a derivative — source files remain unmodified.

## Known Gaps

- 17 scanned/DRM'd files have no extractable text (see `AGENTS.md`)
- Library is ~2017 and earlier — no content on COVID, crypto boom, AI stocks
- Chunk-based retrieval may miss nuanced multi-paragraph arguments
- Investment analysis is educational, not financial advice
