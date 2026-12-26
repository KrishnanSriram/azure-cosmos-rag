"""FastAPI web app: a small UI plus a JSON search API."""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from shared.clients import make_cosmos, make_credential, make_openai
from shared.config import get_settings

from .rag import RagService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("azure").setLevel(logging.WARNING)
log = logging.getLogger("search_app")

if os.getenv("APPLICATIONINSIGHTS_CONNECTION_STRING"):
    # Traces, dependency calls (Cosmos, Foundry) and request metrics to Application Insights.
    from azure.monitor.opentelemetry import configure_azure_monitor

    configure_azure_monitor()

STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # One set of clients per process: connection pooling matters at 100k req/day.
    settings = get_settings()
    credential = make_credential()
    openai = make_openai(settings, credential)
    cosmos = make_cosmos(settings, credential)
    db = cosmos.get_database_client(settings.cosmos_database)
    app.state.rag = RagService(
        settings, openai,
        db.get_container_client(settings.cosmos_container),
        db.get_container_client(settings.cosmos_cache_container),
    )
    log.info("Search app ready (chat=%s, embed=%s)", settings.chat_deployment, settings.embedding_deployment)
    yield
    await openai.close()
    await cosmos.close()
    await credential.close()


app = FastAPI(title="Fintech RAG on Azure Cosmos DB", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=500)
    topK: int = Field(5, ge=1, le=20)
    docType: str | None = None
    region: str | None = None
    product: str | None = None
    summarize: bool = True


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


@app.post("/api/search")
async def search(req: SearchRequest, request: Request):
    rag: RagService = request.app.state.rag
    try:
        result = await rag.search(
            req.query, req.topK,
            {"docType": req.docType, "region": req.region, "product": req.product},
            req.summarize,
        )
    except Exception as exc:
        log.exception("Search failed")
        raise HTTPException(status_code=502, detail=f"Upstream error: {type(exc).__name__}") from exc
    return JSONResponse(result.to_dict())
