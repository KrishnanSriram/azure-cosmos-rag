# Fintech RAG on Azure: Cosmos DB vector search + Microsoft Foundry

A complete reference RAG implementation:

- **Raw data**: ~10 MB JSON of synthetic fintech records in Azure Blob Storage
- **Vectorization job**: Azure Container Apps Job → Foundry `text-embedding-3-small` → Cosmos DB (DiskANN)
- **Semantic search app**: FastAPI + web UI on Azure Container Apps → vector search + `gpt-5.4-mini` cited summaries
- **Sized for ~100,000 searches/day**, keyless (managed identity everywhere), provisioned with the Azure CLI

The write-up is a two-part article: [Part 1: Infrastructure](ARTICLE-PART1-INFRASTRUCTURE.md) and [Part 2: Code](ARTICLE-PART2-CODE.md). Diagrams are in [`docs/`](docs).

![Architecture](docs/architecture.png)

## Repo layout

```
infra/
  00-env.sh               names, regions, model versions, capacities (edit me)
  01-provision.sh         RG, Log Analytics, App Insights, Storage, Cosmos DB (+ 2 vector containers),
                          Foundry + 2 deployments, ACR, 2 managed identities, RBAC, Container Apps env
  02-upload-data.sh       uploads data/fintech_corpus.json to Blob Storage
  03-deploy-apps.sh       az acr build (no local Docker) + Container Apps Job + Container App
  04-run-vectorizer.sh    starts the job and waits for it
  99-teardown.sh          deletes everything
  cosmos/                 vector + indexing policies
src/
  shared/                 config, keyless clients, text prep (chunking, hashing)
  vectorizer/main.py      process 1: blob → chunks → embeddings → Cosmos (idempotent, prunes deletions)
  search_app/             process 2: FastAPI app, RAG pipeline, static UI
  Dockerfile.vectorizer, Dockerfile.search, requirements.txt
data/
  generate_fintech_data.py  deterministic synthetic corpus generator
  fintech_corpus.json       11,418 records, 10.5 MB (seed 42)
docs/                     architecture + design diagrams (SVG/PNG) and the script that draws them
tests/                    13 pytest tests with in-memory fakes of Cosmos DB and Foundry
tools/loadtest.py         fixed-arrival-rate load test
```

## Quick start (Azure)

```bash
az login
./infra/01-provision.sh
./infra/02-upload-data.sh
./infra/03-deploy-apps.sh
./infra/04-run-vectorizer.sh     # prints the app URL when done
```

If a model or version isn't available in your region or quota, edit `LOCATION`, `CHAT_MODEL`, `CHAT_VERSION` or the capacities in `infra/00-env.sh` (check with `az cognitiveservices account list-models`).

## Keeping your variables between sessions and machines

Every command in the articles uses shell variables (names, IDs, endpoints). To keep them:

- **`.env.azure`** (repo root, git-ignored) holds every variable both parts use. It contains no secrets.
- **`source infra/load-env.sh`** loads it into your shell on any machine, selects the right subscription, fetches the two secrets (`LAW_KEY`, `APPI_CS`) live from Azure, and lists anything missing.
- **`infra/save-env.sh <suffix>`** rebuilds `.env.azure` from what exists in Azure if the file is lost. Run it again after Part 2 to record the web app's URL.

## Helper scripts (run with uv)

The scripts in `tools/` declare their own dependencies, so [uv](https://docs.astral.sh/uv/) installs them on first run; no virtualenv needed. Load your variables first (`source .env && source .env.secondary`).

- `uv run tools/check_cache.py` lists what's in the semantic cache and shows how similar reworded questions are (a cached answer is reused at 0.97 or above).
- `uv run tools/loadtest.py $APP_URL --rps 6 --duration 300` load-tests the search app at the design peak.

## Run locally against your Azure resources

After `01-provision.sh` your user has the data-plane roles it needs.

```bash
cd src && pip install -r requirements.txt
export FOUNDRY_ENDPOINT=https://<foundry>.openai.azure.com
export COSMOS_ENDPOINT=https://<cosmos>.documents.azure.com:443/
python -m vectorizer.main                                              # reads the file from Blob Storage
uvicorn search_app.app:app --reload                                     # http://localhost:8000
```

## Tests

```bash
pip install -r src/requirements.txt pytest pytest-asyncio httpx
pytest -q
```

## Configuration (environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `FOUNDRY_ENDPOINT` | required | `https://<resource>.openai.azure.com` (v1 API path is added automatically) |
| `EMBEDDING_DEPLOYMENT` / `EMBEDDING_DIMENSIONS` | `text-embedding-3-small` / `1536` | must match the Cosmos vector policy |
| `CHAT_DEPLOYMENT` | `gpt-5.4-mini` | summary model |
| `CHAT_REASONING_EFFORT` | `low` | set empty for non-reasoning models |
| `COSMOS_ENDPOINT`, `COSMOS_DATABASE`, `COSMOS_CONTAINER`, `COSMOS_CACHE_CONTAINER` | –, `ragdb`, `fintech_docs`, `semantic_cache` | vector store |
| `STORAGE_ACCOUNT_URL`, `STORAGE_CONTAINER`, `SOURCE_BLOB` | –, `raw-data`, `fintech/fintech_corpus.json` | vectorizer input |
| `MIN_SIMILARITY` | `0.30` | drop weak matches before the LLM |
| `CACHE_ENABLED` / `CACHE_SIMILARITY` | `true` / `0.97` | semantic cache |
| `EMBED_BATCH_SIZE` / `UPSERT_CONCURRENCY` | `64` / `16` | vectorizer throughput |
| `AZURE_CLIENT_ID` | set by deploy script | selects the user-assigned managed identity |

## API

`POST /api/search`

```json
{ "query": "Why are international transfers held for review?", "topK": 5,
  "docType": "support_ticket", "region": "UK", "summarize": true }
```

The response contains `answer` (with `[n]` citations), `results` (ranked, with `score`), `cached` (`null` | `memory` | `semantic`) and `timingsMs`.

All data in this repo is synthetic. "NovaPay" and every person, merchant and case number are fictional.
