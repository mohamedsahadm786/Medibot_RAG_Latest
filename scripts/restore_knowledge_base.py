#!/usr/bin/env python
"""
Make sure the Pinecone index matches the chunks in PostgreSQL.

The knowledge base lives in two places that must agree:
  - PostgreSQL `document_chunks` (parent + child text), restored from
    data/document_chunks.dump by deploy/server_deploy.sh
  - Pinecone (one hybrid vector per child chunk, id = child chunk UUID)

This script:
  1. Counts child chunks in PostgreSQL.
  2. Checks the Pinecone index/namespace: right size, and a sample of child
     ids actually present.
  3. If anything is missing or stale, wipes the namespace and re-upserts every
     child chunk (PubMedBERT dense + the saved BM25 sparse vectors), using the
     same ids and metadata the ingestion pipeline writes. No re-chunking, so
     the vectors line up with the restored PostgreSQL rows exactly.

Usage (inside the backend container):
    python scripts/restore_knowledge_base.py            # check, rebuild if needed
    python scripts/restore_knowledge_base.py --check    # check only (exit 1 if not OK)
    python scripts/restore_knowledge_base.py --force    # always rebuild
"""

import argparse
import asyncio
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sqlalchemy as sa

from backend.config import settings
from backend.database import AsyncSessionLocal, engine
from backend.models.database import DocumentChunk

BM25_PATH = "data/bm25_encoder.json"
EMBEDDING_MODEL = "NeuML/pubmedbert-base-embeddings"
DIMENSION = 768
UPSERT_BATCH = 100
SAMPLE_SIZE = 20


async def load_children() -> list[dict]:
    async with AsyncSessionLocal() as session:
        rows = (
            await session.execute(
                sa.select(
                    DocumentChunk.id,
                    DocumentChunk.parent_id,
                    DocumentChunk.content,
                    DocumentChunk.page_number,
                    DocumentChunk.section_heading,
                    DocumentChunk.source_pdf,
                ).where(DocumentChunk.chunk_type == "child")
                .order_by(DocumentChunk.page_number, DocumentChunk.id)
            )
        ).all()
    await engine.dispose()
    return [
        {
            "id": str(r.id),
            "parent_id": str(r.parent_id) if r.parent_id else "",
            "content": r.content,
            "page_number": r.page_number,
            "section_heading": r.section_heading or "",
            "source_pdf": r.source_pdf,
        }
        for r in rows
    ]


def get_index(create: bool):
    from pinecone import Pinecone, ServerlessSpec

    pc = Pinecone(api_key=settings.pinecone_api_key)
    names = [idx.name for idx in pc.list_indexes()]
    if settings.pinecone_index_name not in names:
        if not create:
            return None
        print(f"  creating Pinecone index '{settings.pinecone_index_name}' "
              f"(dim={DIMENSION}, dotproduct, aws us-east-1)...", flush=True)
        pc.create_index(
            name=settings.pinecone_index_name,
            dimension=DIMENSION,
            metric="dotproduct",  # required for hybrid dense + sparse queries
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        for _ in range(60):
            if _is_ready(pc.describe_index(settings.pinecone_index_name).status):
                break
            time.sleep(3)
    desc = pc.describe_index(settings.pinecone_index_name)
    if desc.dimension != DIMENSION or "dotproduct" not in str(desc.metric).lower():
        print(f"  ! index has dimension={desc.dimension}, metric={desc.metric}; "
              f"expected {DIMENSION}/dotproduct", flush=True)
    return pc.Index(settings.pinecone_index_name)


def _is_ready(status) -> bool:
    if hasattr(status, "get"):
        return bool(status.get("ready"))
    return bool(getattr(status, "ready", False))


def namespace_count(index) -> int:
    stats = index.describe_index_stats()
    namespaces = stats.get("namespaces", {}) if hasattr(stats, "get") else stats.namespaces
    ns = namespaces.get(settings.pinecone_namespace) if namespaces else None
    if ns is None:
        return 0
    return int(ns.get("vector_count", 0) if hasattr(ns, "get") else ns.vector_count)


def sample_present(index, children: list[dict]) -> bool:
    ids = [c["id"] for c in random.sample(children, min(SAMPLE_SIZE, len(children)))]
    fetched = index.fetch(ids=ids, namespace=settings.pinecone_namespace)
    vectors = fetched.vectors if hasattr(fetched, "vectors") else fetched.get("vectors", {})
    return len(vectors or {}) == len(ids)


def rebuild(index, children: list[dict]) -> None:
    from pinecone_text.sparse import BM25Encoder
    from sentence_transformers import SentenceTransformer

    if namespace_count(index) > 0:
        print(f"  clearing namespace '{settings.pinecone_namespace}'...", flush=True)
        index.delete(delete_all=True, namespace=settings.pinecone_namespace)
        for _ in range(30):
            if namespace_count(index) == 0:
                break
            time.sleep(2)

    print(f"  loading {EMBEDDING_MODEL} (CPU)...", flush=True)
    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    bm25 = BM25Encoder()
    bm25.load(path=BM25_PATH)

    total = len(children)
    start_time = time.time()
    for start in range(0, total, UPSERT_BATCH):
        batch = children[start:start + UPSERT_BATCH]
        texts = [c["content"] for c in batch]
        dense = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        sparse = bm25.encode_documents(texts)
        vectors = []
        for child, d, s in zip(batch, dense, sparse):
            item = {
                "id": child["id"],
                "values": d.tolist(),
                "metadata": {
                    "child_id": child["id"],
                    "parent_id": child["parent_id"],
                    "page_number": child["page_number"],
                    "section_heading": child["section_heading"],
                    "source_pdf": child["source_pdf"],
                },
            }
            if s and s.get("indices"):
                item["sparse_values"] = s
            vectors.append(item)
        index.upsert(vectors=vectors, namespace=settings.pinecone_namespace)
        done = min(start + UPSERT_BATCH, total)
        elapsed = time.time() - start_time
        eta = elapsed / done * (total - done)
        print(f"  upserted {done}/{total} vectors  (~{eta / 60:.0f} min left)", flush=True)

    for _ in range(30):
        if namespace_count(index) >= total:
            break
        time.sleep(2)


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="check only, never rebuild")
    parser.add_argument("--force", action="store_true", help="always rebuild the namespace")
    args = parser.parse_args()

    if not settings.pinecone_api_key:
        print("ERROR: PINECONE_API_KEY is not set.", flush=True)
        return 2
    if not Path(BM25_PATH).is_file():
        print(f"ERROR: {BM25_PATH} is missing.", flush=True)
        return 2

    children = await load_children()
    print(f"  PostgreSQL: {len(children)} child chunks", flush=True)
    if not children:
        print("ERROR: no child chunks in PostgreSQL; restore the database first.", flush=True)
        return 2

    index = get_index(create=not args.check)
    if index is None:
        print(f"  Pinecone index '{settings.pinecone_index_name}' does not exist.", flush=True)
        return 1

    count = namespace_count(index)
    ok = count == len(children) and sample_present(index, children)
    print(f"  Pinecone: {count} vectors in namespace '{settings.pinecone_namespace}' "
          f"-> {'matches PostgreSQL' if ok else 'does NOT match PostgreSQL'}", flush=True)

    if ok and not args.force:
        return 0
    if args.check:
        return 1

    print(f"  rebuilding Pinecone vectors for {len(children)} chunks "
          f"(about {len(children) / 2400:.0f}-{len(children) / 1200:.0f} min on 2 vCPUs)...", flush=True)
    rebuild(index, children)
    count = namespace_count(index)
    ok = count >= len(children) and sample_present(index, children)
    print(f"  Pinecone now has {count} vectors -> {'OK' if ok else 'still incomplete'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
