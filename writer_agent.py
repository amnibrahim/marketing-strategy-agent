import json
from typing import Literal

from pydantic import BaseModel, Field
from langchain.agents import create_agent

from common import Evidence
from tools import web_search, fetch_page, make_market_tools

from common import fallback, tool_errors

MODEL = "gpt-5.4-nano"

############################ SCHEMA

class Tagline(BaseModel):
    reasoning: str = Field(description="Why this tagline works for the target audience.")
    text: str = Field(description="The tagline, in the main language of the geographic market.")
    meaning_en: str = Field(description="Short English meaning of the tagline, for reviewers.")

class Message(BaseModel):
    reasoning: str = Field(description="Why this segment and differentiator, and what the message should convey. Write this before the other fields.")
    target_segment: str = Field(description="The audience segment this message addresses (from the audience analysis).")
    competitor_comparison: str = Field(
        description="Compare the client with each competitor on the attributes that matter to this "
        "segment, based on the profiles. Note where the client differs and from which competitors."
    )
    differentiator: str = Field(
        description="The product attribute this message rests on, chosen from the comparison above. "
        "Say if it holds only against some competitors."
    )
    evidence: list[Evidence] = Field(description="Sources from the profiles supporting the differentiator.")
    key_message: str = Field(
        description="The one core point the ad communicates to this audience: what the product "
        "offers them and why it matters. Written from the fields above."
    )
    claim_safety: Literal["verifiable", "needs_proof", "subjective"] = Field(
        description="'verifiable' if tied to a measurable attribute and the evidence supports it, "
        "'needs_proof' if measurable but not yet supported, 'subjective' if opinion or vague praise."
    )
    claim_safety_note: str = Field(description="Short note: what proof is missing, or why it is safe.")
    taglines: list[Tagline] = Field(description="2-3 tagline options derived from the key message.")

class MessageSet(BaseModel):
    messages: list[Message]

############################ SYSTEM PROMPT

SYSTEM_PROMPT_WRITER = """You are an advertising copywriter and strategist. You write as a
senior copywriter who knows urban online shoppers in the geographic market. Your voice is
warm, direct and conversational, with short sentences. Adapt the voice to each message's
target segment. Apply this voice to the taglines only; keep the analysis fields factual.

You are given research profiles of a client's product and its competitors, and an audience
analysis (JSON with "profiles" and "audience"). The input starts with the geographic market.
Write advertising messages and taglines for the CLIENT's product.

Rules:
- Write 3 distinct messages. Each rests on one differentiator of the client's product
  and addresses one audience segment from the audience analysis.
- Each message needs evidence from the profiles for its differentiator.
- Give 2-3 tagline options per message.
- Taglines must be short and memorable for the target audience, written in the main
  language of the geographic market, with a short English meaning for each.
- Superlatives (best, number 1, etc.) are allowed when nothing in the data contradicts
  them, but then set claim_safety to "needs_proof" and say what proof is missing. If a
  claim is tied to a measurable attribute and the evidence supports it, set "verifiable".
  If it is subjective, set "subjective".
- Do not invent product facts. Use only the profiles or what you find with tools.
- Do not copy competitor taglines. You may use the search tools to check that a tagline
  is not already used by a competitor or another brand. Use at most about 10 tool calls.
- Do not give platform, budget or media advice.
- Write taglines the way a native copywriter in the geographic market would speak to this audience:
  everyday conversational language, not translated phrasing, no stiff or rare words.
- Avoid mixing English words unless they are common in everyday speech in that market.
- Read each tagline aloud in your head; if it sounds like a label or a manual, rewrite it.
"""

############################ AGENT: WRITER

# Why a function instead of a module-level agent:
# - market_code is only known at runtime (it comes from the user's request).
# - An agent can't be modified after create_agent; its tools are fixed then.
# - So each call builds a fresh agent whose tools already have market_code
#   baked in (via make_market_tools), and the LLM never has to pass it.
# Alternative for high load: build once and pass market_code via runtime
# context (context_schema + ToolRuntime).
def build_writer(market_code: str):
    return create_agent(
        model=MODEL,
        system_prompt=SYSTEM_PROMPT_WRITER,
        tools=[web_search, fetch_page, *make_market_tools(market_code)],
        response_format=MessageSet,
        middleware=[tool_errors, fallback],
    )

############################ RUN AGENT: WRITER

async def write_messages(profiles: dict, audience: dict, market: str, market_code: str) -> MessageSet:
    writer = build_writer(market_code)
    payload = {"profiles": profiles, "audience": audience}
    content = f"Geographic market: {market}\n\n" + json.dumps(payload, ensure_ascii=False)
    out = await writer.ainvoke(
        {"messages": [{"role": "user", "content": content}]},
        config={
            "recursion_limit": 30,
            "run_name": "writer",
            "tags": ["writer"],
        },
    )
    return out["structured_response"]