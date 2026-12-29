"""Bring-your-own-key: a visitor's own model provider, used for one request.

The key arrives in a request header, lives in that request's client object and is never stored,
logged or put in an error message. Visitors choose a provider and a model name but never a URL,
so the server can't be pointed at another host.
"""

import re
from dataclasses import dataclass

from pydantic_ai.models import Model


class BadCredentials(ValueError):
    """The provider, key or model name in the request can't be used. Safe to show to the visitor."""


@dataclass(frozen=True)
class Provider:
    label: str
    default_model: str
    key_url: str
    note: str


PROVIDERS = {
    "anthropic": Provider("Claude (Anthropic)", "claude-sonnet-5-6", "https://platform.claude.com/settings/keys",
                          "Billed to your Anthropic account. Claude Pro and Max logins can't be used here, only API keys."),
    "openai": Provider("OpenAI", "gpt-6.2-sol", "https://platform.openai.com/api-keys",
                       "Billed to your OpenAI account."),
    "google": Provider("Gemini (Google)", "gemini-3.5-flash-lite", "https://aistudio.google.com/apikey",
                       "Has a free tier. Google may use free-tier prompts to improve its products."),
}

_KEY = re.compile(r"[\x21-\x7e]{16,400}")
_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}")


def visitor_model(provider: str, key: str, model: str | None = None) -> Model:
    """A model that calls `provider` with the visitor's key."""
    if provider not in PROVIDERS:
        raise BadCredentials("Unknown provider. Choose one of: " + ", ".join(PROVIDERS))
    if not _KEY.fullmatch(key):
        raise BadCredentials("That doesn't look like an API key.")
    name = model or PROVIDERS[provider].default_model
    if not _MODEL.fullmatch(name):
        raise BadCredentials("That doesn't look like a model name.")
    # Imported here: each SDK takes memory, and a small server rarely needs all three.
    if provider == "anthropic":
        from pydantic_ai.models.anthropic import AnthropicModel
        from pydantic_ai.providers.anthropic import AnthropicProvider
        return AnthropicModel(name, provider=AnthropicProvider(api_key=key, base_url="https://api.anthropic.com"))
    if provider == "openai":
        from pydantic_ai.models.openai import OpenAIResponsesModel
        from pydantic_ai.providers.openai import OpenAIProvider
        return OpenAIResponsesModel(name, provider=OpenAIProvider(api_key=key, base_url="https://api.openai.com/v1"))
    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.providers.google import GoogleProvider
    return GoogleModel(name, provider=GoogleProvider(api_key=key))
