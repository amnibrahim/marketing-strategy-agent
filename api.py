import os
import re
import json
import uuid
import logging
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints

from common import BASE_DIR, RUNS_DIR, INPUT_FILE, REPORT_FILE, DECK_FILE
from pipeline import run_pipeline

STATUS_FILE = "status.json"
PPTX_TYPE = "application/vnd.openxmlformats-officedocument.presentationml.presentation"

log = logging.getLogger("api")
app = FastAPI()

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class RunRequest(BaseModel):
    product: Name
    competitors: list[Name] = Field(min_length=1, max_length=5)
    market: Name
    market_code: str = Field(pattern=r"^[A-Za-z]{2}$")


def _run_dir(run_id: str) -> Path:
    if not re.fullmatch(r"[a-z0-9-]+", run_id):
        raise HTTPException(404, "Run not found.")
    return RUNS_DIR / run_id


def _write_status(run_dir: Path, status: str, step: int, error: str | None = None):
    tmp = run_dir / "status.tmp"
    tmp.write_text(json.dumps({"status": status, "step": step, "error": error}), encoding="utf-8")
    os.replace(tmp, run_dir / STATUS_FILE)


async def _execute(run_dir: Path):
    current = {"step": 1}

    def on_step(n: int):
        current["step"] = n
        _write_status(run_dir, "running", n)

    try:
        await run_pipeline(run_dir, on_step)
        _write_status(run_dir, "done", 5)
    except Exception as e:
        log.exception("Run %s failed", run_dir.name)
        if type(e).__name__ == "OpenAIModerationError":
            message = "One of the inputs was flagged by the content filter. Please change it and try again."
        else:
            message = "The run failed. Please try again."
        _write_status(run_dir, "error", current["step"], message)


@app.post("/api/runs")
async def create_run(req: RunRequest, background: BackgroundTasks):
    run_id = uuid.uuid4().hex[:12]
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True)
    (run_dir / INPUT_FILE).write_text(json.dumps(req.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
    _write_status(run_dir, "running", 1)
    background.add_task(_execute, run_dir)
    return {"run_id": run_id}


@app.get("/api/runs/{run_id}")
async def get_run(run_id: str):
    run_dir = _run_dir(run_id)
    status_path = run_dir / STATUS_FILE
    report_path = run_dir / REPORT_FILE
    if status_path.exists():
        state = json.loads(status_path.read_text(encoding="utf-8"))
    elif report_path.exists():  # saved demo folder without a status file
        state = {"status": "done", "step": 5, "error": None}
    else:
        raise HTTPException(404, "Run not found.")
    if state["status"] == "done":
        state["report_md"] = report_path.read_text(encoding="utf-8")
    return state


@app.get("/api/runs/{run_id}/deck")
async def get_deck(run_id: str):
    path = _run_dir(run_id) / DECK_FILE
    if not path.exists():
        raise HTTPException(404, "Deck not ready.")
    return FileResponse(path, filename="deck.pptx", media_type=PPTX_TYPE)

app.mount("/", StaticFiles(directory=BASE_DIR / "static", html=True), name="static")