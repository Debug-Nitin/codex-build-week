# Resource Battle

A turn-based terminal simulation where 4 AI agents gather, manage energy,
and trade off speed vs. safety over a shared, limited resource pool.

## What it is

Four agents (aggressive / cautious / opportunist / collaborative) compete
for Food, Water, Tools, and Energy Cells over N rounds. Each turn the full
board is printed, agents decide via LLM (or mock heuristic), contested
resources go to a weighted contest, and trades are proposed and resolved.
The agent with the highest combined inventory value + remaining energy wins.

## Install

```bash
pip install -r requirements.txt
```

## Run

**CLI — Mock mode** (no API key needed, local heuristic policy):
```bash
python main.py --mock
```

**CLI — Live mode** (calls OpenAI-compatible API):
```bash
cp .env.example .env          # then add your OPENAI_API_KEY
python main.py
```

**CLI — Custom rounds:**
```bash
python main.py --mock --rounds 10
```

**Web dashboard** (visual browser UI, Step/Autoplay controls):
```bash
python main.py --web
# Then open http://127.0.0.1:8000 in your browser
```

Alternatively with uvicorn directly:
```bash
uvicorn main:app --reload
```

## Mock mode

If `OPENAI_API_KEY` is absent/empty, or `--mock` is passed, the game runs
entirely with a built-in heuristic policy biased by each agent's personality.
No network calls are made. The strategic trade-offs (speed/safety, energy
management, trading) are fully playable offline.

## Model

Override the model with `OPENAI_MODEL=gpt-4o` in `.env` (default: `gpt-4o-mini`).
