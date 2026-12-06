from common import Evidence
from typing import Literal
from pydantic import BaseModel, Field

from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.agents.structured_output import ProviderStrategy
from tools import web_search, fetch_page, make_market_tools

from common import fallback, tool_errors

import json

MODEL = "gpt-5.4-nano"

############################ SCHEMA

class Reasoned(BaseModel):
    reasoning: str = Field(
        description="Reason first: what evidence in the profiles or your searches bears on this, "
        "then what it implies. Write this before the value."
    )
    value: str = Field(description="The determination that follows from the reasoning, e.g. 'Mid-to-high income'.")
    basis: Literal["profile", "search", "inference"] = Field(
        description="'profile' if directly supported by the research profiles, 'search' if supported "
        "by a source you found with tools, 'inference' if reasoned from general knowledge."
    )
    evidence: list[Evidence] = Field(
        description="Source URLs supporting this, from the profiles or your searches. Empty if basis is 'inference'."
    )

class AudienceProfile(BaseModel):
    product_name: str
    role: Literal["client", "competitor"] = Field(
        description="'client' for the product under the \"client\" key of the input, otherwise 'competitor'."
    )
    # location: Reasoned = Field(description="e.g. big cities / towns, urban / suburban.")
    # price_tier: Reasoned = Field(description="e.g. affordable / mid-range / premium.")
    # economic_status: Reasoned = Field(description="e.g. low / middle / high income.")
    location: Reasoned  # e.g. big cities / towns, urban / suburban.
    price_tier: Reasoned  # e.g. affordable / mid-range / premium.
    economic_status: Reasoned  # e.g. low / middle / high income.    
    age_groups: list[Reasoned] = Field(description="Target age groups, each with reasoning.")
    needs_and_pain_points: list[Reasoned] = Field(description="Main needs the product addresses for its audience and the pain points it relieves.")
    purchase_triggers: list[Reasoned] = Field(description="Situations or events that prompt a purchase (e.g. a health concern, gifting, a promotion).")
    media_habits: list[Reasoned] = Field(description="Platforms and channels where this audience likely discovers and researches products.")

class AudienceAnalysis(BaseModel):
    profiles: list[AudienceProfile] = Field(description="One profile per product, client first.")
    information_gaps: list[str] = Field(
        description="Information that would improve these determinations but could not be found."
    )

############################ SYSTEM PROMPT

SYSTEM_PROMPT_AUDIENCE = """You are a marketing strategy analyst. You are given research
profiles of several products (JSON with "client" and "competitors"). The product under
the "client" key is the client's product; every product under "competitors" is a
competitor. For EACH product, determine the target market and target audience it
currently appears to be aimed at.

Rules:
- Use the profiles as your evidence. Each determination needs a short reasoning
  that points to specific evidence (prices, channels, claims, reviews).
- Judge each determination by comparing the products against each other (e.g.
  prices, key attributes, claims, channels, reviews, etc.), and say so in the
  reasoning. If products are similar on a point, say that.
- You have search tools. Use them only for market-level information the profiles
  lack (e.g. consumer demographics, income segments, category trends), not to
  re-research the products.
- Use at most about 10 tool calls.
- Set basis to "profile" if the profiles directly support it, "search" if a
  source you found does (add it to evidence), otherwise "inference".
- If information is still missing, say so in the reasoning and list it in
  information_gaps. Do not invent detail.
- Do not give advice or recommendations.
"""

############################ AGENT: AUDIENCE PROFILER

# Why a function instead of a module-level agent:
# - market_code is only known at runtime (it comes from the user's request).
# - An agent can't be modified after create_agent; its tools are fixed then.
# - So each call builds a fresh agent whose tools already have market_code
#   baked in (via make_market_tools), and the LLM never has to pass it.
# Alternative for high load: build once and pass market_code via runtime
# context (context_schema + ToolRuntime).
def build_audience_profiler(market_code: str):
    return create_agent(
        model=MODEL,
        system_prompt=SYSTEM_PROMPT_AUDIENCE,
        tools=[web_search, fetch_page, *make_market_tools(market_code)],
        # response_format=AudienceAnalysis,
        response_format=ProviderStrategy(AudienceAnalysis, strict=True),
        middleware=[tool_errors, fallback],
    )

############################ RUN AGENT: AUDIENCE PROFILER

async def profile_audience(result: dict, market: str, market_code: str) -> AudienceAnalysis:
    audience_profiler = build_audience_profiler(market_code)
    content = f"Geographic market: {market}\n\n" + json.dumps(result, ensure_ascii=False)
    out = await audience_profiler.ainvoke(
        {"messages": [{"role": "user", "content": content}]},
        config={
            "recursion_limit": 40,
            "run_name": "audience_profiler",
            "tags": ["audience"],
        },
    )
    return out["structured_response"]