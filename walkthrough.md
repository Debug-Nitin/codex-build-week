# Resource Battle — Walkthrough of Changes

## What Was Built

This project was rebuilt from scratch from an unrelated "Debate Arena" FastAPI web app into a complete, self-contained **Resource Battle** multi-agent simulation. Here's a summary of every change made.

---

## Phase 1 — Cleanup

The following files from the old "Debate Arena" project were deleted:

| Removed | Reason |
|---|---|
| `static/index.html` | Frontend for Debate Arena, not needed |
| `static/app.js` | Debate Arena JS logic |
| `static/style.css` | Debate Arena styles |
| `requirement.txt` | Wrong filename, contained FastAPI/pydantic/uvicorn junk for the wrong project |
| `.env-demo` | Redundant, replaced by `.env.example` |

---

## Phase 2 — main.py (complete rewrite)

`main.py` was rewritten as a single dense file (~700 lines) with 7 clearly separated sections:

### CONFIG
- `ENERGY_MAX`, `ENERGY_DECAY_PER_TURN`, `ENERGY_REST_GAIN` — energy system constants
- `ACTION_DEFS` — numeric definitions for all 4 actions: `gather_fast`, `gather_safe`, `rest`, `trade`
  - Fast gather: 20 energy cost, 55% success, yields 3–6 resources
  - Safe gather: 8 energy cost, 90% success, yields 1–3 resources
- `MODEL_NAME` — configurable via `OPENAI_MODEL` env var (default: `gpt-4o-mini`)

### RESOURCES
- 4 resource types: Food, Water, Tools, Energy Cells
- Each has a value weight used in final scoring
- Shared pool starts at fixed quantities and depletes as agents gather

### AGENT
- `Agent` class: name, personality, energy (0–100), per-resource inventory, last action, incapacitation flag
- `score()` method: inventory value + remaining energy
- 4 agents with shuffled names (Axel/Bria/Coda/Dex) and shuffled personalities

### MOCK POLICY
- Fully playable offline heuristic, no API calls
- Each personality biases action weights differently:
  - **aggressive** — prefers `gather_fast`, high risk tolerance
  - **cautious** — prefers `gather_safe`, rests proactively
  - **opportunist** — picks best risk/reward based on current energy
  - **collaborative** — prefers trading, helps low-energy teammates
- Trade offers are built from actual inventory state

### LLM CLIENT (OpenAI-compatible)
- Calls OpenAI chat completions API with a full board-state prompt
- Parses strict JSON response; retries once on bad JSON; falls back to mock for that turn
- On auth/connection error, switches the entire run to mock mode with a clear notice

### GAME ENGINE
- `Game` class: wraps all state, turn history, and the `run_full_turn()` method
- `resolve_contest()`: when 2+ agents target the same resource, winner chosen by energy-weighted random draw
- `resolve_trade()`: personality-biased acceptance probability; validates inventory before executing
- `print_board()`: ASCII board printed every turn showing pool levels and all agent states
- Energy decay applied before actions each turn; incapacitation at 0 energy; revival after resting above threshold

### WEB DASHBOARD
- Embedded single-page HTML dashboard served via FastAPI (no external files needed)
- Shows live pool bars, per-agent energy bars, inventory, last action, and score
- Step button: advance one turn at a time
- Autoplay button: auto-steps every 1 second
- Reset button: clears all state
- Color-coded event log (green=success, red=fail, yellow=trade, purple=contest)

### MAIN LOOP
- `--mock` flag: force mock mode even if API key is present
- `--rounds N` flag: set number of rounds (default 15)
- `--web` flag: launch the FastAPI server via uvicorn instead of running CLI

---

## Phase 3 — Supporting Files

### requirements.txt
```
openai>=1.0.0
python-dotenv>=1.0.0
fastapi>=0.100.0
uvicorn>=0.20.0
```

### .env.example
```
OPENAI_API_KEY=
```

### README.md
Updated with all run commands: CLI mock, CLI live, custom rounds, web dashboard, and uvicorn direct.

---

## How to Run

```bash
# Install
pip install -r requirements.txt

# CLI mock (no API key needed)
python main.py --mock

# CLI live (needs OPENAI_API_KEY in .env)
python main.py

# Web dashboard (open http://127.0.0.1:8000)
python main.py --web
```

---

## Verification

| Check | Result |
|---|---|
| `python main.py --mock --rounds 3` | Exit 0, full turn-by-turn output + scoreboard |
| `uvicorn main:app` / `python main.py --web` | HTTP 200, 26 KB dashboard HTML served |
| `requirements.txt` install | All 4 packages install cleanly, no extra deps |
