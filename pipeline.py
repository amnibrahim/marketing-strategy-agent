import json
from pathlib import Path
from typing import Callable

from langsmith import traceable

from common import (
    INPUT_FILE, PROFILES_FILE, AUDIENCE_FILE, MESSAGES_FILE,
    PLATFORM_FILE, REPORT_FILE, DECK_FILE,
)
from research_agent import run_research
from audience_agent import profile_audience
from writer_agent import write_messages
from platform_agent import plan_platforms
from report_agent import write_report
from deck_agent import make_slides
from slide_kit import build_deck

def _read_json(run_dir: Path, name: str):
    path = run_dir / name
    if not path.exists():
        raise FileNotFoundError(f"{name} not found. Run the earlier steps first.")
    return json.loads(path.read_text(encoding="utf-8"))

async def step_research(run_dir: Path):
    inp = _read_json(run_dir, INPUT_FILE)
    result = await run_research(inp["product"], inp["competitors"], inp["market"], inp["market_code"])
    (run_dir / PROFILES_FILE).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

async def step_audience(run_dir: Path):
    inp = _read_json(run_dir, INPUT_FILE)
    profiles = _read_json(run_dir, PROFILES_FILE)
    audience = await profile_audience(profiles, inp["market"], inp["market_code"])
    (run_dir / AUDIENCE_FILE).write_text(audience.model_dump_json(indent=2), encoding="utf-8")

async def step_writer(run_dir: Path):
    inp = _read_json(run_dir, INPUT_FILE)
    profiles = _read_json(run_dir, PROFILES_FILE)
    audience = _read_json(run_dir, AUDIENCE_FILE)
    messages = await write_messages(profiles, audience, inp["market"], inp["market_code"])
    (run_dir / MESSAGES_FILE).write_text(messages.model_dump_json(indent=2), encoding="utf-8")

async def step_platform(run_dir: Path):
    inp = _read_json(run_dir, INPUT_FILE)
    profiles = _read_json(run_dir, PROFILES_FILE)
    audience = _read_json(run_dir, AUDIENCE_FILE)
    messages = _read_json(run_dir, MESSAGES_FILE)
    plan = await plan_platforms(profiles, audience, messages, inp["market"], inp["market_code"])
    (run_dir / PLATFORM_FILE).write_text(plan.model_dump_json(indent=2), encoding="utf-8")

async def step_report(run_dir: Path):
    market = _read_json(run_dir, INPUT_FILE)["market"]
    profiles = _read_json(run_dir, PROFILES_FILE)
    audience = _read_json(run_dir, AUDIENCE_FILE)
    messages = _read_json(run_dir, MESSAGES_FILE)
    platform = _read_json(run_dir, PLATFORM_FILE)
    report = await write_report(profiles, audience, messages, platform, market)
    (run_dir / REPORT_FILE).write_text(report, encoding="utf-8")

async def step_deck(run_dir: Path):
    path = run_dir / REPORT_FILE
    if not path.exists():
        raise FileNotFoundError(f"{REPORT_FILE} not found. Run the report step first.")
    slides = await make_slides(path.read_text(encoding="utf-8"))
    build_deck(slides, run_dir / DECK_FILE)

# The 5 sidebar steps. Step 5 builds the report and then the deck.
PIPELINE = [
    [step_research],
    [step_audience],
    [step_writer],
    [step_platform],
    [step_report, step_deck],
]

def _no_progress(step: int) -> None:
    pass

@traceable(name="pipeline")
async def run_pipeline(run_dir: Path, on_step: Callable[[int], None] = _no_progress):
    for number, group in enumerate(PIPELINE, start=1):
        on_step(number)
        for step in group:
            await step(run_dir)