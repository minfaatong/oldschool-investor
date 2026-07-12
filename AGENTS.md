# Trading Library RAG — Agent Context

## What is this?

A local vector search database over 110+ trading and investment ebooks. Built with ChromaDB + sentence-transformers. Runs fully offline.

## Access

- **DB location:** `/home/ngcheewei/Documents/trading-library-rag/ebooks_rag_db/`
- **Ingestion script:** `ingest_ebooks.py`
- **Collection name:** `ebooks`
- **Embedding model:** `all-MiniLM-L6-v2` (384-dim, cosine similarity)

## How to query from OpenClaw

```python
import chromadb
from sentence_transformers import SentenceTransformer

db = chromadb.PersistentClient(path="/home/ngcheewei/Documents/trading-library-rag/ebooks_rag_db")
col = db.get_collection("ebooks")
model = SentenceTransformer("all-MiniLM-L6-v2")

results = col.query(
    query_embeddings=model.encode(["your question here"]).tolist(),
    n_results=5
)
```

## Coverage highlights

| Category | Count | Examples |
|----------|-------|---------|
| Value investing | 10+ | Intelligent Investor, Security Analysis, Buffett books |
| Technical analysis | 20+ | Murphy, Pring, Bulkowski, Nison candlestick series |
| Trading psychology | 10+ | Mark Douglas, Trading in the Zone, Disciplined Trader |
| Trading systems | 15+ | Turtle Trading, Trend Following, Come Into My Trading Room |
| Market Wizards | 4 | Market Wizards, New Market Wizards, Stock Market Wizards |
| Forex | 20+ | Naked Forex, Currency Trading, COT reports |
| Options | 3 | Option Volatility & Pricing, Spread Strategies |
| Behavioral finance | 5 | Fooled by Randomness, Irrational Exuberance, Madness of Crowds |
| Finance stories | 10+ | Liar's Poker, The Big Short, Flash Boys, When Genius Failed |
| General investing | 15+ | Random Walk, Common Sense Investing, A Random Walk |

## Known gaps

17 files have no extractable text (scanned/image-only PDFs or DRM'd MOBIs). See README.md for the full list. These could be OCR'd later with tesseract if needed.

## Investment Analysis Skill

A Skill Workshop proposal (`trading-library-analysis`) captures the workflow for using this RAG:
1. Pull live market data for tickers
2. Query the RAG for relevant book wisdom
3. Synthesize into buy/hold/sell verdicts with confidence levels

See `WORKFLOW.md` for the quick reference, or apply the skill via the workshop.

## Maintenance

- Run `python3 ingest_ebooks.py` to index new/changed books
- Deduplicates by SHA-256 hash of first 64KB + file size
- Preserves previously processed files via `processed_hashes.json`
