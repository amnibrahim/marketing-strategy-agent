from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field

MODEL = "gpt-4o-mini"

class Slide(BaseModel):
    reasoning: str = Field(
        description="What this slide must convey to the client and which parts of the report support it."
    )
    title: str = Field(description="Slide title, at most 35 characters.")
    key_points: list[str] = Field(
        description="Exactly 3 points, each one sentence. Facts from the report only."
    )
    takeaway: str = Field(description="One sentence: what the client should take from this slide.")

class Deck(BaseModel):
    slides: list[Slide]

SYSTEM_PROMPT_DECK = """You turn a marketing strategy report into a presentation for a client meeting.

Write 6 slides in this order:
1. Product position against competitors
2. Target audience
3. Advertising messages
4. Taglines (original text, with the English meaning in parentheses)
5. Platform plan (channels, formats, frequency, duration)
6. Next steps

Rules:
- Use only facts from the report. Do not add facts, numbers, or claims.
- Each slide has exactly 3 - 5 key points, one sentence each, and one takeaway sentence.
- Titles are at most 35 characters.
- Plain, direct language. No marketing hype.
"""

llm = init_chat_model(MODEL, model_provider="openai").with_structured_output(Deck)

async def make_slides(report_md: str) -> list[Slide]:
    deck = await llm.ainvoke(
        [
            {"role": "system", "content": SYSTEM_PROMPT_DECK},
            {"role": "user", "content": report_md},
        ],
        config={
            "run_name": "deck_writer", 
            "tags": ["deck"]
        },
    )
    return deck.slides