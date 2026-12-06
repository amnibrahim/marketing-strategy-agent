import os
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(override=True)

from langchain_core.tools import tool
from langchain_tavily import TavilySearch, TavilyExtract
from langchain_community.utilities import GoogleSerperAPIWrapper, WikipediaAPIWrapper
from langchain.mcp import MCPAdapter

from common import HL

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", BASE_DIR / "output"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

_tavily = TavilySearch(max_results=5)
_extract = TavilyExtract()

############################ TOOLS

@tool
def web_search(query: str) -> dict:
    """General web search that returns cleaned page content. Good for product
    information, news and general mentions, among other things."""
    return _tavily.invoke({"query": query})

@tool
def fetch_page(url: str) -> dict:
    """Read the full content of a web page from its URL."""
    return _extract.invoke({"urls": [url]})

def make_market_tools(market_code: str):
    hl = HL.get(market_code.upper(), "en")
    serper = GoogleSerperAPIWrapper(gl=market_code.lower(), hl=hl)
    wiki = WikipediaAPIWrapper(lang=hl.split("-")[0], top_k_results=1)

    @tool
    def google_search(query: str) -> str:
        """Google search localized to the target market. Supports operators such as
        site: to restrict results to one platform (e.g. 'site:instagram.com <product>',
        'site:tiktok.com <product>'). Do not use double quotes. Good for reviews, discussions and social media mentions."""
        return serper.run(query.replace('"', ""))

    @tool
    def wikipedia(query: str) -> str:
        """Look up a company or brand on Wikipedia. Returns little if no page exists."""
        return wiki.run(query)

    return [google_search, wikipedia]

async def load_exa_tools():
    key = os.getenv("EXA_API_KEY")
    url = f"https://mcp.exa.ai/mcp?exaApiKey={key}" if key else "https://mcp.exa.ai/mcp"
    async with MCPAdapter("https://mcp.exa.ai/mcp") as adapter:
        tools = await adapter.list_tools()
    print("MCP tools available:", [t.name for t in tools])  # remove after the first run
    return [t for t in tools if t.name == "web_search_exa"]