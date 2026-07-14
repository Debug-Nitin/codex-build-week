Role & Objective
You are an autonomous coding agent operating in this repository via Kiro CLI. Your job has two phases: first clean up whatever is currently in this directory, then build one cohesive, runnable project from scratch that implements the "Resource Battle" game described below. Do not ask clarifying questions before starting — make reasonable assumptions, document them in your final summary, and deliver a complete working project in this one pass.
Phase 1 — Audit & Clean (do this before writing any new code)
List every file in the current directory recursively (exclude .git, node_modules, venv, __pycache__).
For each existing file, decide: is it a leftover/incomplete attempt at this game, scratch/junk, broken, or genuinely reusable? Use your judgement — you do not need to ask me file-by-file.
Delete or overwrite anything that is dead code, duplicated, broken, or superseded by the new build. Keep only version-control files and anything you explicitly decide is worth reusing.
End state of Phase 1: a clean directory ready for the new project. Note what you removed and why — you'll report this at the end.
Phase 2 — Project Structure (strict minimum-file constraint)
Build the project with at most these 4 files — no extra folders, test suites, or scaffolding:
main.py — the entire game: config, resources, agents, game engine, Claude client wrapper, mock fallback, and the CLI entry point (if __name__ == "__main__":)
requirements.txt — only what's needed (expect just anthropic)
.env.example — one line: ANTHROPIC_API_KEY=
README.md — under 40 lines: what it is, install steps, how to run, how mock mode works
Keep main.py as one dense, clearly organized file — sectioned with comments/classes (CONFIG, RESOURCES, AGENT, GAME ENGINE, CLAUDE CLIENT, MOCK POLICY, MAIN LOOP) — rather than splitting into many small modules.
Phase 3 — Game Design Spec (what main.py must implement)
Build "Resource Battle": a turn-based, terminal-visible simulation where 4 AI agents gather, manage energy, and trade off speed versus safety over a shared, limited resource pool. It should feel like a system with real consequences, not flavor text over randomness.
Implement concretely:
Shared resource pool: a few resource types (e.g. Food, Water, Tools, Energy Cells), each with a finite starting quantity, printed as a visible shared board every turn.
Agents: 4 agents, each with a name, inventory, energy (0–100), and a personality label (e.g. aggressive, cautious, opportunist, collaborative) that biases its decisions.
Energy system: every action costs energy; energy also decays passively each turn. At 0 energy an agent is incapacitated (skips turns) until it rests back above a threshold.
Speed vs. safety trade-off: agents choose FAST actions (higher yield, higher energy cost, real chance of failure/loss) or SAFE actions (lower yield, low energy cost, reliable). Define actual numeric probabilities and costs in code — this is the core mechanic, not cosmetic.
Visible coordination: before each turn, show all agents the full board state — everyone's energy, inventory, and last action — so reactions to what others just did are possible and visible to a human watching the CLI.
Trading: agents can propose and accept/reject trades with each other each turn; log every offer and outcome.
Contested gathering: if 2+ agents target the same scarce resource in the same turn, resolve it with a contest (e.g. weighted by speed/energy) instead of arbitrarily picking one.
Win condition: run for N rounds (default 15, configurable via --rounds), then rank agents by a score combining inventory value and remaining energy; or end early if only one agent is still active.
Console output: a clear, readable board + action log every turn so the strategy is visible as it unfolds.
Phase 4 — Claude Integration + Mock Fallback (required, not optional)
Each agent's decision each turn comes from calling the Anthropic API (anthropic Python SDK) with a prompt containing: the agent's own state, the full visible board, the list of legal actions, and its personality bias. Have Claude return a strict JSON action (e.g. {"action": "gather_fast", "target": "Water", "trade_offer": null}), parsed defensively — retry once on bad JSON, then fall back to the mock policy for that single decision if it still fails.
Make the model name configurable, e.g. MODEL_NAME = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5") — check docs.claude.com for current model IDs rather than assuming, since these change.
Mock mode: at startup, check OPENAI_API_KEY. If it's missing, or any API call raises an auth/connection error, automatically switch the entire run to mock mode (print one clear notice) and use a local heuristic policy instead — no more API calls for the rest of the run. The mock policy must still respect each agent's personality and the speed/safety trade-off (e.g. weighted random choice biased by current energy and personality), so the game is fully playable and still demonstrates the strategic trade-offs with zero API access.
Also support a --mock CLI flag to force mock mode even with a key present, for testing.
Phase 5 — Run & Acceptance Criteria
Before reporting done, verify:
pip install -r requirements.txt succeeds with no other dependencies.
python main.py --mock runs to completion with no API key set, producing full turn-by-turn output and a final ranked scoreboard.
python main.py with a valid OPENAI_API_KEY in .env calls the real API for decisions and runs with the same structure.
Total file count in the repo (excluding .git) is exactly 4.
Give a short final summary: what was removed in Phase 1, the final file list, and the exact commands to run both modes.
Constraints
Python 3.10+, standard library + openai only. No web framework, no database, no GUI — terminal only.
Do not create more than the 4 files listed above.

