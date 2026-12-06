import json
from typing import Literal

from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain.agents.structured_output import ProviderStrategy

from tools import web_search, fetch_page, make_market_tools

from common import fallback, tool_errors

MODEL = "gpt-5.4-nano"

############################ SCHEMA

class ChannelPlan(BaseModel):
    channel_reasoning: str = Field(
        description="One or two sentences: why this group of platforms and this specific channel, "
        "tied to the audience's media habits and the profiles."
    )
    group: Literal["social_media", "real_life_event", "ooh", "other"] = Field(
        description="Platform group. Use 'other' for marketplace or KOL placements."
    )
    channel: str = Field(
        description="The specific channel, e.g. Instagram, TikTok, a named marketplace, a type of event."
    )
    format_reasoning: str = Field(description="One or two sentences: why this format.")
    content_format: str = Field(description="e.g. reels, story, feed, booth, installation, workshop.")
    message_reasoning: str = Field(description="One or two sentences: why this message suits this channel.")
    message_carried: str = Field(description="Which given message or tagline this channel delivers.")
    frequency_reasoning: str = Field(description="One or two sentences: why this frequency.")
    frequency_range: str = Field(description="A range, e.g. '3-5 posts per week'.")

class PlanOption(BaseModel):
    reasoning: str = Field(
        description="One or two sentences: why this mix suits the audience and messages at this budget level."
    )
    budget_level: Literal["low", "mid", "high"] = Field(
        description="Scale of the plan only. No cost figures."
    )
    channels: list[ChannelPlan] = Field(description="2-4 channels.")
    duration_reasoning: str = Field(description="One or two sentences: why this duration.")
    duration_range: str = Field(description="A range for the whole plan, e.g. '6-8 weeks'.")

class PlatformPlan(BaseModel):
    plans: list[PlanOption]

############################ SYSTEM PROMPT

SYSTEM_PROMPT_PLATFORM = """You are a media planning strategist. You are given research
profiles of a client's product and its competitors, an audience analysis, and advertising
messages with taglines (JSON with "profiles", "audience" and "messages"). The input starts
with the geographic market. Recommend where and how to deliver the messages for the
CLIENT's product.

Rules:
- Write 1 plan. Choose the budget level (low, mid or high) that best fits the audience and
  messages, and say why. Use 1-4 channels.
- Base channel choices on the audience's media habits and on the profiles (where the product
  is sold, where it and its competitors are active). Name specific channels (e.g. Instagram,
  TikTok, a named marketplace, a type of event), not just platform groups. Include KOL or
  marketplace placements where they fit.
- Every channel must deliver one of the given messages or taglines.
- Give ranges for frequency and duration, not exact figures.
- Keep each reasoning to one or two sentences.
- Describe the budget level by the scale of the plan only. Do not give cost figures.
- Do not rewrite the messages or taglines.
- You may use the search tools for audience data and platform usage in the market. Use at
  most about 10 tool calls.
"""

############################ AGENT: PLANNER

# Why a function instead of a module-level agent:
# - market_code is only known at runtime (it comes from the user's request).
# - An agent can't be modified after create_agent; its tools are fixed then.
# - So each call builds a fresh agent whose tools already have market_code
#   baked in (via make_market_tools), and the LLM never has to pass it.
# Alternative for high load: build once and pass market_code via runtime
# context (context_schema + ToolRuntime).
def build_platform_planner(market_code: str):
    return create_agent(
        model=MODEL,
        system_prompt=SYSTEM_PROMPT_PLATFORM,
        tools=[web_search, fetch_page, *make_market_tools(market_code)],
        # response_format=PlatformPlan,
        response_format=ProviderStrategy(PlatformPlan, strict=True),
        middleware=[tool_errors, fallback],
    )

############################ RUN AGENT: PLANNER

async def plan_platforms(profiles: dict, audience: dict, messages: dict, market: str, market_code: str) -> PlatformPlan:
    platform_planner = build_platform_planner(market_code)
    payload = {"profiles": profiles, "audience": audience, "messages": messages}
    content = f"Geographic market: {market}\n\n" + json.dumps(payload, ensure_ascii=False)
    out = await platform_planner.ainvoke(
        {"messages": [{"role": "user", "content": content}]},
        config={
            "recursion_limit": 30,
            "run_name": "platform_planner",
            "tags": ["platform"],
        },
    )
    return out["structured_response"]