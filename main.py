import sys
import json
import asyncio

from common import OUTPUT_DIR, RUNS_DIR, INPUT_FILE
from pipeline import (
    step_research, step_audience, step_writer,
    step_platform, step_report, step_deck, run_pipeline,
)

CLIENT_PRODUCT = "Comvita"
COMPETITORS_PRODUCT = ["Best Honey", "Nutrifarm", "Madurasa", "Madu TJ"]
MARKET = "Indonesia"
MARKET_CODE = "ID"

RUN_DIR = OUTPUT_DIR / "dev"

STEPS = {
    "research": step_research,
    "audience": step_audience,
    "writer": step_writer,
    "platform": step_platform,
    "report": step_report,
    "deck": step_deck,
    "all": run_pipeline,
}

if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "audience"  # running research agent (output: profiles.json) is costly, so the default never triggers research agent
    if step not in STEPS:
        raise SystemExit(f"Unknown step '{step}'. Choose from: {', '.join(STEPS)}")
    if len(sys.argv) > 2:  # re-run a step on a saved run, e.g. output/runs/705b1aa9648e
        run_dir = RUNS_DIR / sys.argv[2]
    else:
        run_dir = RUN_DIR
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / INPUT_FILE).write_text(
            json.dumps(
                {"product": CLIENT_PRODUCT, "competitors": COMPETITORS_PRODUCT, "market": MARKET, "market_code": MARKET_CODE},
                ensure_ascii=False, indent=2,
            ),
            encoding="utf-8",
        )
    try:
        asyncio.run(STEPS[step](run_dir))
    except FileNotFoundError as e:
        raise SystemExit(str(e))