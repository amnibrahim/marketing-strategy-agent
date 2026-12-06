import os
from pathlib import Path
from pydantic import BaseModel, Field
from typing import Literal
from langchain.agents.middleware import ModelFallbackMiddleware, ToolErrorMiddleware

from dotenv import load_dotenv
load_dotenv(override=True)

# Search language (Serper hl) for the demo markets. Any other country uses "en".
HL = {"ID": "id", "TW": "zh-tw"}

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", BASE_DIR / "output"))
RUNS_DIR = OUTPUT_DIR / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = "input.json"
PROFILES_FILE = "profiles.json"
AUDIENCE_FILE = "audience.json"
MESSAGES_FILE = "messages.json"
PLATFORM_FILE = "platform_plan.json"
REPORT_FILE = "report.md"
DECK_FILE = "deck.pptx"

# should have used stronger or at least as strong as the current LLM model used for reseacher agent
# due to limited financial resources for API key credits in other LLM platforms, gpt-4o-mini is chosen to simulate mode fallback 
fallback = ModelFallbackMiddleware("openai:gpt-4o-mini")

def _tool_error_message(error, request):
    return f"This tool call failed ({type(error).__name__}). Use a different tool or query."
tool_errors = ToolErrorMiddleware(_tool_error_message)

############################ BASIC SCHEMA

class Evidence(BaseModel):
	value: str = Field(description="Source URL.")
	snippet: str | None = Field(description="Short verbatim quote from the source. Null if no direct quote is available.")

class Finding(BaseModel):
	value: str | None = Field(description="The finding, or null if no source supports it.")
	confidence: Literal["high", "medium", "low"] = Field(description="low if there is only one source or sources conflict.")
	evidence: list[Evidence] = Field(description="Sources supporting the value.")