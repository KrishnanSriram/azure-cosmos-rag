# /// script
# requires-python = ">=3.11"
# dependencies = ["azure-identity", "azure-cosmos", "openai"]
# ///
import os
import sys

from azure.cosmos import CosmosClient
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from openai import OpenAI

THRESHOLD = 0.97  # same as CACHE_SIMILARITY in the search app
EXAMPLES = [
    "Why was a crypto withdrawal put on hold?",
    "why was a crypto withdrawal put on hold",
    "Why was my crypto withdrawal held?",
    "Why are crypto withdrawals put on hold?",
    "How are duplicate charge disputes resolved?",
]


def require(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        sys.exit(f"{name} is not set. Run: source .env && source .env.secondary")
    return value


def main() -> None:
    credential = DefaultAzureCredential()

    # 1. What's in the cache?
    cosmos = CosmosClient(require("COSMOS_ENDPOINT"), credential=credential)
    cache = cosmos.get_database_client(os.environ.get("COSMOS_DATABASE", "ragdb")).get_container_client(
        os.environ.get("COSMOS_CACHE_CONTAINER", "semantic_cache")
    )
    rows = list(cache.query_items("SELECT c.query, c.scope FROM c", enable_cross_partition_query=True))
    print(f"{len(rows)} entries in the semantic cache")
    for r in rows:
        print(f"  {r.get('scope', ''):<10} {r.get('query', '')}")

    # 2. How similar are the questions to the first one?
    questions = sys.argv[1:] or EXAMPLES
    token = get_bearer_token_provider(credential, "https://cognitiveservices.azure.com/.default")
    client = OpenAI(base_url=require("FOUNDRY_ENDPOINT").rstrip("/") + "/openai/v1/", api_key=token)
    resp = client.embeddings.create(
        model=os.environ.get("EMBEDDING_DEPLOYMENT", "text-embedding-3-small"), input=questions, dimensions=1536
    )
    vectors = [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]
    print(f"\nSimilarity to: \"{questions[0]}\"  (cache hit at {THRESHOLD} or above)")
    for q, v in zip(questions[1:], vectors[1:]):
        score = sum(a * b for a, b in zip(vectors[0], v))  # vectors are normalized: dot product = cosine
        verdict = "hit " if score >= THRESHOLD else "miss"
        print(f"  {score:.4f}  {verdict}  {q}")


if __name__ == "__main__":
    main()
