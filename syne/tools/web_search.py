"""Web Search Tool — search the web via the provider registry (/search).

Drivers: Tavily, Brave, SerpApi, Exa AI (see web_search_providers.py).
The default provider is tried first; on failure the remaining providers are
tried in list order.
"""

import logging

from .web_search_providers import run_search

logger = logging.getLogger("syne.tools.web_search")


async def web_search_handler(query: str, count: int = 5) -> str:
    """Search the web with the default provider, falling back in list order."""
    if not query:
        return "Error: Query is required."
    try:
        count = int(count)
    except (TypeError, ValueError):
        count = 5
    count = min(max(count, 1), 10)
    try:
        return await run_search(query, count)
    except Exception as e:
        logger.error(f"Web search error: {e}")
        return f"Error: {str(e)}"


# Tool metadata for registration
from ..security import TOOL_PERMISSIONS  # single source of truth

WEB_SEARCH_TOOL = {
    "name": "web_search",
    "description": "Search the web for information",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query",
            },
            "count": {
                "type": "integer",
                "description": "Number of results to return (1-10)",
                "default": 5,
            },
        },
        "required": ["query"],
    },
    "handler": web_search_handler,
    "permission": TOOL_PERMISSIONS["web_search"],
}
