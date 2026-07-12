# 📚 Trading Library RAG

A local, fully offline RAG (Retrieval-Augmented Generation) system over 110+ trading and investment ebooks.

## Overview

Ingests PDFs, EPUBs, MOBIs, and AZWs from the ebook archive, extracts text, chunks it, embeds with `all-MiniLM-L6-v2`, and stores in ChromaDB for semantic search.

### Stats

| Metric | Value |
|--------|-------|
| Total files scanned | 160 |
| Books indexed | 110 |
| Skipped (duplicate format) | 33 |
| Skipped (no extractable text) | 17 |
| Total chunks | 115,249 |
| Embedding model | all-MiniLM-L6-v2 (384-dim) |
| Chunk size | 1,000 chars (200 overlap) |
| Vector DB size | ~1.1 GB |
| Extraction time | ~12 min |

## Structure

```
trading-library-rag/
├── README.md              ← this file
├── AGENTS.md              ← project context for OpenClaw
├── ingest_ebooks.py       ← ingestion pipeline script
├── query_rag.py           ← query/search script (to create)
├── ebooks_rag_db/         ← ChromaDB persistent vector store
│   ├── chroma.sqlite3
│   └── <uuid>/
│       ├── header.bin
│       ├── data_level0.bin
│       ├── length.bin
│       ├── link_lists.bin
│       └── index_metadata.pickle
└── ebooks_extracted/
    └── processed_hashes.json  ← dedup tracker
```

## Source

Ebooks live at `/home/ngcheewei/Documents/ebooks/`. The RAG index is a derivative — the source files remain unmodified.

## How to Use

### Query the index (Python)

```python
import chromadb
from sentence_transformers import SentenceTransformer

db = chromadb.PersistentClient(path="ebooks_rag_db")
col = db.get_collection("ebooks")
model = SentenceTransformer("all-MiniLM-L6-v2")

query = "What does Mark Douglas say about trading psychology?"
results = col.query(query_embeddings=model.encode([query]).tolist(), n_results=5)

for r in results["documents"][0]:
    print(r[:300])
    print("---")
```

### Re-index (add new books)

```bash
python3 ingest_ebooks.py
```

It skips already-processed files by hash — only new/changed books get indexed.

## Skipped Files

17 files had no extractable text (scanned/image-only PDFs or DRM'd MOBIs):

- Common Stocks and Uncommon Profits (2003) [scanned PDF]
- Option Volatility & Pricing (1994) [scanned PDF]
- Technical Analysis of the Financial Markets (1999) [scanned PDF]
- The Candlestick Course (2003) [scanned PDF]
- Technical Analysis Explained 4th ed (2002) [scanned PDF]
- The Five Rules for Successful Stock Investing (2004) [scanned PDF]
- Mastering the Trade 1st ed (2006) [scanned PDF]
- Millionaire Traders (2007) [scanned PDF]
- Japanese Candlestick Charting Techniques 2nd ed (2001) [scanned PDF]
- The Handbook of Technical Analysis (2016) [corrupt PDF]
- The Blind Side (2007) [DRM'd MOBI]
- Moneyball (2004) [DRM'd MOBI]
- A Random Walk 10th ed (2012) [DRM'd MOBI]
- How to Make Money in Stocks 4th ed (2009) [DRM'd MOBI]
- Technical Analysis of Stock Trends Explained (2013) [DRM'd MOBI]
- University of Berkshire Hathaway (2017) [DRM'd MOBI]
- The Intelligent Investor (2003) [DRM'd MOBI]

## Notes

- ChromaDB backend with cosine similarity
- Embeddings run locally — no API calls, no data leaves the machine
- Designed to be queried by OpenClaw via ChromaDB's Python client
