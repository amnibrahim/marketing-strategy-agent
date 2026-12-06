import json
import re

from langchain.chat_models import init_chat_model

MODEL = "gpt-5.4-nano"

SYSTEM_PROMPT_REPORT = """You write a strategy report for a marketing strategist at an advertising agency.

You receive four JSON inputs from earlier steps: product profiles (client and competitors), audience analysis, advertising messages with taglines, and a platform plan. You also receive the geographic market.

Write the report in English, in Markdown, with exactly these sections:

# Marketing Strategy Report: <client product>, <geographic market>

## 1. Summary
5-7 lines: the client product, its position against competitors, the main audience, the strongest message, and the recommended channels.

## 2. Product and competitor overview
A comparison table (product, price range, key attributes, where sold, reputation), then 3-5 lines on what separates the client from the competitors.

## 3. Target audience
One short block per audience profile: who they are, needs and pain points, purchase triggers, media habits. Mention information gaps at the end if the input lists any.

## 4. Messages and taglines
For each message: target segment, key message, how it differs from competitors, and its taglines. Write each tagline in its original language, followed by its English meaning in parentheses.

## 5. Platform plan
For each plan: budget level, a table of channel, content format, message carried, frequency, then the duration range. Include the reasoning in one line per channel.

Rules:
- Use only facts present in the inputs. Do not add facts, numbers, or claims.
- If an input is missing a detail, leave it out; do not fill it in.
- Do not write a Sources section; it is added separately.
- Plain, direct language. No marketing hype.
"""

llm = init_chat_model(MODEL, model_provider="openai")

async def write_report(profiles, audience, messages, platform, market) -> str:
    payload = (
        f"Geographic market: {market}\n\n"
        f"PRODUCT PROFILES:\n{json.dumps(profiles, ensure_ascii=False)}\n\n"
        f"AUDIENCE ANALYSIS:\n{json.dumps(audience, ensure_ascii=False)}\n\n"
        f"MESSAGES:\n{json.dumps(messages, ensure_ascii=False)}\n\n"
        f"PLATFORM PLAN:\n{json.dumps(platform, ensure_ascii=False)}"
    )

    response = await llm.ainvoke(
        [
            {"role": "system", "content": SYSTEM_PROMPT_REPORT},
            {"role": "user", "content": payload},
        ],
        config={"run_name": "report_writer", "tags": ["report"]},
    )
    report = response.text

    # Sources: collected from the inputs, never written by the model
    urls = sorted(set(re.findall(r"https?://[^\s\"\\\)\]>,]+", payload)))
    sources = "\n".join(f"- {u}" for u in urls)
    return f"{report.rstrip()}\n\n## Sources\n{sources}\n"