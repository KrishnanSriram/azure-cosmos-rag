"""Async Azure clients authenticated with Microsoft Entra ID (no keys anywhere).

In Azure Container Apps, set AZURE_CLIENT_ID to the user-assigned managed
identity's client id and DefaultAzureCredential will use it. Locally it falls
back to your `az login` session.
"""
from __future__ import annotations

from azure.cosmos.aio import CosmosClient
from azure.identity.aio import DefaultAzureCredential, get_bearer_token_provider
from openai import AsyncOpenAI

from .config import Settings

COGNITIVE_SCOPE = "https://cognitiveservices.azure.com/.default"


def make_credential() -> DefaultAzureCredential:
    return DefaultAzureCredential(exclude_interactive_browser_credential=True)


def make_openai(settings: Settings, credential: DefaultAzureCredential) -> AsyncOpenAI:
    token_provider = get_bearer_token_provider(credential, COGNITIVE_SCOPE)
    # The v1 endpoint works with the stock OpenAI client; api_key accepts an
    # async callable that returns a fresh Entra token before each request.
    return AsyncOpenAI(base_url=settings.openai_base_url, api_key=token_provider, max_retries=6, timeout=60)


def make_cosmos(settings: Settings, credential: DefaultAzureCredential) -> CosmosClient:
    return CosmosClient(settings.cosmos_endpoint, credential=credential)
