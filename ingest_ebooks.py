#!/usr/bin/env python3
"""
Ingest ebooks from /home/ngcheewei/Documents/ebooks/ into a ChromaDB RAG store.
Handles PDF, EPUB, MOBI, AZW. Deduplicates by file hash.
Chunks text and embeds with sentence-transformers.
"""

import os
import sys
import json
import hashlib
import re
import subprocess
import traceback
import tempfile
from pathlib import Path
from datetime import datetime

# Text extraction
import pdfplumber
import ebooklib
from ebooklib import epub

# RAG stack
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

# ── Config ──────────────────────────────────────────────────────────────
EBOOKS_DIR = Path("/home/ngcheewei/Documents/ebooks")
DB_DIR = Path("/home/ngcheewei/.openclaw/workspace/ebooks_rag_db")
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
BATCH_SIZE = 32
EXTRACTED_DIR = Path("/home/ngcheewei/.openclaw/workspace/ebooks_extracted")
HASH_CACHE_FILE = EXTRACTED_DIR / "processed_hashes.json"
MODEL_NAME = "all-MiniLM-L6-v2"
PDF_TIMEOUT = 300  # seconds per PDF

EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
DB_DIR.mkdir(parents=True, exist_ok=True)


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        chunk = f.read(65536)
        h.update(chunk)
        f.seek(0, 2)
        h.update(str(f.tell()).encode())
    return h.hexdigest()


def slugify(title: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", title).strip("_").lower()[:80]


def load_processed_hashes() -> set:
    if HASH_CACHE_FILE.exists():
        return set(json.loads(HASH_CACHE_FILE.read_text()))
    return set()


def save_processed_hashes(hashes: set):
    HASH_CACHE_FILE.write_text(json.dumps(sorted(hashes), indent=2))


# ── Text Extraction ─────────────────────────────────────────────────────

def extract_pdf_pdftotext(path: Path) -> str:
    """Extract using pdftotext (fast, handles layout well)."""
    try:
        result = subprocess.run(
            ["pdftotext", "-layout", str(path), "-"],
            capture_output=True, timeout=PDF_TIMEOUT
        )
        text = result.stdout.decode("utf-8", errors="replace")
        # pdftotext returns form feed chars for images pages
        # Check if there's actual text
        clean = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', text).strip()
        return clean
    except subprocess.TimeoutExpired:
        print(f"    ⏰ pdftotext timed out after {PDF_TIMEOUT}s")
        return ""
    except FileNotFoundError:
        return ""


def _pdfplumber_worker(q, path_str):
    """Worker function for pdfplumber extraction (module-level for pickling)."""
    pages = []
    try:
        with pdfplumber.open(path_str) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    pages.append(text)
        q.put("\n\n".join(pages) if pages else "")
    except Exception as e:
        q.put(f"__ERROR__:{e}")


def extract_pdf_pdfplumber(path: Path) -> str:
    """Extract using pdfplumber in a subprocess with hard timeout."""
    import multiprocessing
    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_pdfplumber_worker, args=(q, str(path)), daemon=True)
    proc.start()
    proc.join(timeout=120)
    if proc.is_alive():
        proc.kill()
        proc.join()
        print(f"    ⏰ pdfplumber timed out")
        return ""
    try:
        result = q.get_nowait()
    except:
        result = ""
    if isinstance(result, str) and result.startswith("__ERROR__"):
        print(f"    ⚠ pdfplumber: {result[9:]}")
        return ""
    return result


def extract_pdf(path: Path) -> str:
    """Extract text from PDF. Try pdftotext first (fastest), fallback to pdfplumber."""
    text = extract_pdf_pdftotext(path)
    if len(text) > 200:
        return text
    
    # pdftotext got little — might be a complex layout PDF, try pdfplumber
    text2 = extract_pdf_pdfplumber(path)
    if len(text2) > len(text):
        return text2
    return text


def extract_epub(path: Path) -> str:
    try:
        book = epub.read_epub(str(path))
        texts = []
        for item in book.get_items():
            if item.get_type() == ebooklib.ITEM_DOCUMENT:
                content = item.get_content()
                if isinstance(content, bytes):
                    try:
                        texts.append(content.decode("utf-8"))
                    except:
                        texts.append(content.decode("latin-1"))
        return "\n\n".join(texts)
    except Exception as e:
        print(f"    ⚠ EPUB error: {e}")
        return ""


def extract_mobi_azw(path: Path) -> str:
    """Try calibre's ebook-convert if available."""
    try:
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
            out_path = tmp.name
        result = subprocess.run(
            ["ebook-convert", str(path), out_path],
            capture_output=True, text=True, timeout=120
        )
        if result.returncode == 0 and Path(out_path).exists():
            text = Path(out_path).read_text(encoding="utf-8", errors="replace")
            Path(out_path).unlink(missing_ok=True)
            return text
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    except Exception as e:
        print(f"    ⚠ MOBI/AZW error: {e}")
    return ""


def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_pdf(path)
    elif suffix == ".epub":
        return extract_epub(path)
    elif suffix in (".mobi", ".azw"):
        return extract_mobi_azw(path)
    return ""


# ── Chunking ────────────────────────────────────────────────────────────

def chunk_text(text: str, title: str, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP) -> list[dict]:
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {3,}", " ", text)

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            search_area = text[start:end]
            para_break = search_area.rfind("\n\n")
            if para_break > chunk_size // 2:
                end = start + para_break + 2
            else:
                sentence_end = max(
                    search_area.rfind(". "),
                    search_area.rfind("?\n"),
                    search_area.rfind("!\n"),
                    search_area.rfind(".\n"),
                )
                if sentence_end > chunk_size // 2:
                    end = start + sentence_end + 1

        chunk_text = text[start:end].strip()
        if len(chunk_text) > 50:
            chunks.append({
                "text": chunk_text,
                "title": title,
                "chunk_index": len(chunks),
            })
        start = end - overlap if end < len(text) else len(text)

    return chunks


# ── Main ────────────────────────────────────────────────────────────────

def main():
    print(f"🔍 Scanning {EBOOKS_DIR} recursively...")
    start_time = datetime.now()

    ebook_files = []
    for root, dirs, files in os.walk(EBOOKS_DIR):
        for f in files:
            p = Path(root) / f
            if p.suffix.lower() in (".pdf", ".epub", ".mobi", ".azw"):
                if f.startswith("._") or f.startswith("."):
                    continue
                ebook_files.append(p)

    print(f"📚 Found {len(ebook_files)} ebook files")

    processed = load_processed_hashes()
    print(f"✅ Already processed: {len(processed)} hashes")

    print(f"🧠 Loading embedding model: {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    embedding_dim = model.get_embedding_dimension()
    print(f"   Embedding dimension: {embedding_dim}")

    print(f"🗄️  Connecting to ChromaDB at {DB_DIR}...")
    client = chromadb.PersistentClient(
        path=str(DB_DIR),
        settings=Settings(anonymized_telemetry=False)
    )

    try:
        collection = client.get_collection("ebooks")
        print(f"   Collection 'ebooks' exists.")
    except:
        collection = client.create_collection(
            name="ebooks",
            metadata={"hnsw:space": "cosine"}
        )
        print(f"   Created new collection 'ebooks'.")

    total_chunks = 0
    new_files = 0
    skipped_hash = 0
    skipped_empty = 0
    errors = []

    for ebook_path in ebook_files:
        fhash = file_hash(ebook_path)
        if fhash in processed:
            skipped_hash += 1
            continue

        rel_path = ebook_path.relative_to(EBOOKS_DIR)
        title = ebook_path.stem
        print(f"  📖 {ebook_path.name}")

        try:
            text = extract_text(ebook_path)
        except Exception as e:
            print(f"    ❌ {e}")
            errors.append((str(rel_path), str(e)))
            continue

        if not text or len(text.strip()) < 100:
            print(f"    ⚠ No extractable text ({len(text) if text else 0} chars)")
            skipped_empty += 1
            processed.add(fhash)
            continue

        chunks = chunk_text(text, title)
        if not chunks:
            print(f"    ⚠ No chunks produced")
            processed.add(fhash)
            skipped_empty += 1
            continue

        ids, documents, metadatas = [], [], []
        for ch in chunks:
            chunk_id = f"{slugify(title)}_{fhash[:12]}_{ch['chunk_index']}"
            ids.append(chunk_id)
            documents.append(ch["text"])
            metadatas.append({
                "title": ch["title"],
                "chunk_index": ch["chunk_index"],
                "source": str(rel_path),
                "hash": fhash,
            })

        for i in range(0, len(documents), BATCH_SIZE):
            batch_ids = ids[i:i+BATCH_SIZE]
            batch_docs = documents[i:i+BATCH_SIZE]
            batch_meta = metadatas[i:i+BATCH_SIZE]
            embeddings = model.encode(batch_docs, show_progress_bar=False).tolist()
            collection.add(
                ids=batch_ids,
                embeddings=embeddings,
                documents=batch_docs,
                metadatas=batch_meta,
            )

        total_chunks += len(chunks)
        new_files += 1
        processed.add(fhash)
        print(f"    ✓ {len(chunks)} chunks")

        if new_files % 10 == 0:
            save_processed_hashes(processed)

    save_processed_hashes(processed)

    elapsed = (datetime.now() - start_time).total_seconds()
    print(f"\n{'='*60}")
    print(f"📊 SUMMARY")
    print(f"{'='*60}")
    print(f"  Total files:        {len(ebook_files)}")
    print(f"  Newly indexed:      {new_files}")
    print(f"  Skipped (dup hash): {skipped_hash}")
    print(f"  Skipped (no text):  {skipped_empty}")
    print(f"  Errors:             {len(errors)}")
    print(f"  Total chunks:       {total_chunks}")
    print(f"  Time:               {elapsed:.0f}s")
    print(f"  DB:                 {DB_DIR}")

    if errors:
        print(f"\n⚠️  Errors:")
        for p, e in errors[:10]:
            print(f"  {p}: {e}")

    count = collection.count()
    print(f"\n📈 Collection size: {count} chunks")
    
    if count > 0:
        sample = collection.peek()
        print(f"  Sample: [{sample['metadatas'][0]['title']}] "
              f"{sample['documents'][0][:200]}...")

    print(f"\n✅ Done!")


if __name__ == "__main__":
    main()
