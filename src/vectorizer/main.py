"""
Vectorization job (process 1 of 2).

Reads the raw JSON corpus from Blob Storage, embeds each record with a
Microsoft Foundry embedding deployment, and writes the vectors to Cosmos DB.

Safe to re-run: each item stores a hash of its text and the embedding model,
so unchanged records are skipped and records removed from the source are
deleted from Cosmos DB.

In Azure:  az containerapp job start -g $RG -n $JOB
Locally:   cd src && python -m vectorizer.main   (after az login and loading the env files)
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass

from azure.storage.blob.aio import BlobServiceClient
from openai import AsyncOpenAI, RateLimitError

from shared.clients import make_cosmos, make_credential, make_openai
from shared.config import Settings, get_settings
from shared.text import chunk_text, content_hash, embedding_text

log = logging.getLogger("vectorizer")

# Fields copied from the source record onto every item (used for filters and display).
CARRY_FIELDS = ("docType", "title", "product", "productName", "region", "tags", "createdAt", "metadata")


@dataclass
class Stats:
    records: int = 0
    skipped: int = 0
    deleted: int = 0
    embedded: int = 0
    upserted: int = 0
    failed: int = 0


def build_chunks(records: list[dict], settings: Settings) -> list[dict]:
    """Turn source records into Cosmos items (without embeddings yet)."""
    items: list[dict] = []
    for rec in records:
        if not rec.get("id") or not rec.get("content"):
            continue
        parts = chunk_text(embedding_text(rec), settings.chunk_tokens, settings.chunk_overlap)
        for i, part in enumerate(parts):
            item = {
                "id": rec["id"] if len(parts) == 1 else f"{rec['id']}:{i}",
                "docId": rec["id"],
                "chunk": i,
                "content": rec["content"] if len(parts) == 1 else part,
                "embeddingText": part,
                "contentHash": content_hash(part, settings.embedding_deployment, settings.embedding_dimensions),
            }
            item.update({f: rec[f] for f in CARRY_FIELDS if f in rec})
            item.setdefault("docType", "unknown")  # the partition key must exist
            items.append(item)
    return items


async def load_records(settings: Settings, credential) -> list[dict]:
    async with BlobServiceClient(settings.storage_account_url, credential=credential) as svc:
        blob = svc.get_blob_client(settings.storage_container, settings.source_blob)
        raw = await (await blob.download_blob()).readall()
    return json.loads(raw)


async def existing_index(container) -> dict[str, tuple[str, str]]:
    """id -> (contentHash, docType) for everything already in Cosmos DB (no vectors returned)."""
    out: dict[str, tuple[str, str]] = {}
    async for row in container.query_items("SELECT c.id, c.contentHash, c.docType FROM c"):
        out[row["id"]] = (row.get("contentHash", ""), row.get("docType", "unknown"))
    return out


async def embed_batch(client: AsyncOpenAI, settings: Settings, texts: list[str]) -> list[list[float]]:
    """Embed one batch, waiting and retrying if the deployment's per-minute limit is hit."""
    delay = 2.0
    for _ in range(8):
        try:
            resp = await client.embeddings.create(
                model=settings.embedding_deployment, input=texts, dimensions=settings.embedding_dimensions
            )
            return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]
        except RateLimitError:
            log.warning("Rate-limited; waiting %.0fs", delay)
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60)
    raise RuntimeError("Embedding failed after repeated rate limiting")


async def run() -> Stats:
    settings = get_settings()
    stats = Stats()
    started = time.perf_counter()
    credential = make_credential()
    openai = make_openai(settings, credential)
    cosmos = make_cosmos(settings, credential)
    try:
        records = await load_records(settings, credential)
        items = build_chunks(records, settings)
        stats.records = len(records)

        container = cosmos.get_database_client(settings.cosmos_database).get_container_client(settings.cosmos_container)
        known = await existing_index(container)

        # 1. Delete items whose source record is gone.
        current = {it["id"] for it in items}
        for stale_id, (_, pk) in known.items():
            if stale_id not in current:
                await container.delete_item(stale_id, partition_key=pk)
                stats.deleted += 1

        # 2. Skip items whose text and model haven't changed.
        todo = [it for it in items if known.get(it["id"], ("", ""))[0] != it["contentHash"]]
        stats.skipped = len(items) - len(todo)
        log.info("%d records: %d to embed, %d unchanged, %d deleted", stats.records, len(todo), stats.skipped, stats.deleted)

        # 3. Embed in batches and write to Cosmos DB, a few writes at a time.
        sem = asyncio.Semaphore(settings.upsert_concurrency)

        async def upsert(item: dict):
            async with sem:
                try:
                    await container.upsert_item(item)
                    stats.upserted += 1
                except Exception as exc:
                    stats.failed += 1
                    log.error("Write failed for %s: %s", item["id"], exc)

        bs = settings.embed_batch_size
        for start in range(0, len(todo), bs):
            batch = todo[start : start + bs]
            vectors = await embed_batch(openai, settings, [b.pop("embeddingText") for b in batch])
            for item, vec in zip(batch, vectors):
                item["embedding"] = vec
            stats.embedded += len(batch)
            await asyncio.gather(*(upsert(i) for i in batch))
            if (start // bs) % 20 == 0:
                log.info("Progress: %d/%d", min(start + bs, len(todo)), len(todo))
    finally:
        await openai.close()
        await cosmos.close()
        await credential.close()

    log.info("Done in %.0fs: %s", time.perf_counter() - started, stats)
    if stats.failed:
        raise SystemExit(f"{stats.failed} writes failed")
    return stats


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("azure").setLevel(logging.WARNING)
    asyncio.run(run())


if __name__ == "__main__":
    main()
