import os

from langchain_core.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults

_tavily = TavilySearchResults(
    max_results=5,
    tavily_api_key=os.environ.get("TAVILY_API_KEY", ""),
)


@tool
def web_search(query: str) -> str:
    """Search the internet for external or real-time information not available in internal documents or database.

    Args:
        query: A focused search query string.

    Returns formatted results with title, URL, and content snippet.
    """
    results = _tavily.invoke(query)

    if not results:
        return "No results found for this query."

    chunks = []
    for r in results:
        title = r.get("title", "")
        url = r.get("url", "")
        content = r.get("content", "").strip()
        header = f"[Source: {title} | URL: {url}]"
        chunks.append(f"{header}\n{content}")

    return "\n\n---\n\n".join(chunks)
