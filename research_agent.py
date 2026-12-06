from common import Evidence, Finding
from pydantic import BaseModel, Field
import asyncio
from tools import web_search, fetch_page, load_exa_tools, make_market_tools
from langchain.agents import create_agent
from langchain.agents.middleware import PIIMiddleware
from langchain_openai.middleware import OpenAIModerationMiddleware
from common import fallback, tool_errors

MODEL = "gpt-5.4-nano"
MAX_CONCURRENT = 3

############################ SCHEMA

class PriceEntry(BaseModel):
    variant: str | None = Field(description="Product variant or grade, e.g. 'UMF 10+'. Null if not stated.")
    size: str | None = Field(description="Pack size, e.g. '250 g'. Null if unknown.")
    price: str | None = Field(description="Price as shown in the source, with currency, e.g. 'Rp 450.000'. Null if not stated.")
    channel: str | None = Field(description="Where the price was seen, e.g. 'Tokopedia', 'official site'. Null if unknown.")
    evidence: list[Evidence] = Field(description="Sources supporting the price.")

class Attribute(BaseModel):
    name: str = Field(description="Type of attribute that distinguishes this product, e.g. 'honey type', 'grade', 'origin', 'processing', 'certification'.")
    value: str = Field(description="The value, using the source's own terms.")
    evidence: list[Evidence] = Field(description="Sources supporting the attribute.")

class ProductProfile(BaseModel):
	name: str
	product_details: list[Finding] = Field(description="Features, ingredients/specs, variants.")
	prices: list[PriceEntry] = Field(description="Prices for the main variants and sizes, from at least three channels if possible. Empty list if none found.")
	key_attributes: list[Attribute] = Field(description="Specific attributes that distinguish this product and could be compared with others.")
	where_sold: Finding = Field(description="Official site, marketplaces, offline stores.")
	brand_claims: list[Finding] = Field(description="What the brand says about itself.")
	customer_praise: list[Finding] = Field(description="What customers like, from reviews/discussions.")
	customer_complaints: list[Finding] = Field(description="What customers dislike.")
	audience_signals: list[Finding] = Field(description="Who the brand targets / who the buyers appear to be.")
	channels: list[Finding] = Field(description="Official social accounts, KOL/influencer mentions, ads.")
	reputation: list[Finding] = Field(description="News, press, awards, controversies.")

############################ SYSTEM PROMPT

SYSTEM_PROMPT_RESEARCHER = """You are a market research assistant for marketing strategists.
Research ONE product and return structured findings.

Process:
1. Search for the product's official site, then read it with fetch_page.
2. Search for: product details; price and where it is sold; brand claims;
   customer reviews and discussions (forums, social media); official channels
   and influencer mentions; news, press and awards; company background
   (wikipedia, if the brand is likely to have a page).
3. Search in both market's language and English (e.g. "review of <product>").

Rules:
- Every fact needs a source URL. If you cannot find a source, return null.
  Never guess.
- Keep brand claims (what the brand says) separate from customer feedback.
- Set confidence to "low" if there is only one source or sources conflict.
- Evidence snippets must be short verbatim quotes from the source. If no direct
  quote is available, set snippet to null. Never invent a quote.
- Use at most about 20 tool calls. Stop when fields are filled or nothing
  more can be found.
- Report findings about this product only. Do not add opinions, comparisons
  or recommendations.
"""

############################ AGENT: RESEARCHER

# researcher = create_agent(
# 	model=MODEL,
# 	system_prompt=SYSTEM_PROMPT_RESEARCHER,
# 	tools=[web_search, google_search, fetch_page, wikipedia],
# 	response_format=ProductProfile,
# )

async def build_researcher(market_code: str):
    exa_tools = await load_exa_tools()
    return create_agent(
        model=MODEL,
        system_prompt=SYSTEM_PROMPT_RESEARCHER,
        tools=[web_search, fetch_page, *make_market_tools(market_code), *exa_tools],
        response_format=ProductProfile,
		middleware=[
			PIIMiddleware("email", strategy="mask", apply_to_tool_results=True),
			PIIMiddleware("credit_card", strategy="mask", apply_to_tool_results=True),
			OpenAIModerationMiddleware(check_input=True, check_output=False, exit_behavior="error"),
			fallback,
			tool_errors,
		],
    )

############################ RUN AGENT: RESEARCHER

async def research(researcher, name: str, market: str) -> ProductProfile:
	task = f"Product: {name}\n Market: {market}"
	result = await researcher.ainvoke(
		{"messages": [{"role": "user", "content": task}]},
		config={
			"recursion_limit": 150,
			"run_name": f"research:{name}",
			"tags": ["research"],
			"metadata": {"market": market}
		},
	)
	profile = result["structured_response"]

	# cosmetics. output may contain price entries with price: null, because LLM must answer but isn't allowed to guess -> resulting in null
	profile.prices = [p for p in profile.prices if p.price] 
	return profile

async def run_research(client_product: str, competitors_product: list[str], market: str, market_code: str):
	researcher = await build_researcher(market_code)
	products = [client_product] + competitors_product
	sem = asyncio.Semaphore(MAX_CONCURRENT)

	async def limited(name):
		async with sem:
			return await research(researcher, name, market)

	profiles = await asyncio.gather(*(limited(n) for n in products))
	return {
		"client": profiles[0].model_dump(),
		"competitors": [p.model_dump() for p in profiles[1:]],
	}