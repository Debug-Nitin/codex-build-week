"""
Resource Battle -- A turn-based terminal simulation.

4 AI agents gather, manage energy, and trade off speed vs. safety
over a shared limited resource pool. Decisions come from an LLM
(OpenAI-compatible API) or a local heuristic mock policy.

Sections:
  CONFIG         -- tunable constants
  RESOURCES      -- resource pool and types
  AGENT          -- agent state and inventory
  MOCK POLICY    -- heuristic decision-maker (no API required)
  CLAUDE CLIENT  -- LLM wrapper with retry + fallback
  GAME ENGINE    -- contest resolution, trade logic, turn runner
  MAIN LOOP      -- CLI entry point
"""

import argparse
import json
import os
import random
import sys
from copy import deepcopy

# Force UTF-8 output so Unicode box chars never crash on Windows CP1252.
# We use plain ASCII anyway, but this guards any future additions.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv

load_dotenv()

# Web server imports
try:
    from fastapi import FastAPI, Request
    from fastapi.responses import HTMLResponse, JSONResponse
except ImportError:
    FastAPI = None


# =============================================================
#  CONFIG
# =============================================================

MODEL_NAME: str = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
DEFAULT_ROUNDS: int = 15

# Energy
ENERGY_MAX: int = 100
ENERGY_DECAY_PER_TURN: int = 5        # passive energy loss each turn
ENERGY_REST_GAIN: int = 20            # gain when resting
ENERGY_INCAP_THRESHOLD: int = 10      # below this -> skip turn (incapacitated)
ENERGY_REVIVE_THRESHOLD: int = 30     # must rest until above this to act again

# Actions -- (energy_cost, success_probability, resource_yield_range)
ACTION_DEFS: dict = {
    "gather_fast": {
        "energy_cost": 20,
        "success_prob": 0.55,
        "yield_range": (3, 6),
        "label": "[FAST] gather",
    },
    "gather_safe": {
        "energy_cost": 8,
        "success_prob": 0.90,
        "yield_range": (1, 3),
        "label": "[SAFE] gather",
    },
    "rest": {
        "energy_cost": 0,
        "success_prob": 1.0,
        "yield_range": (0, 0),
        "label": "[REST]",
    },
    "trade": {
        "energy_cost": 5,
        "success_prob": 1.0,
        "yield_range": (0, 0),
        "label": "[TRADE]",
    },
}

LEGAL_ACTIONS = list(ACTION_DEFS.keys())

# =============================================================
#  RESOURCES
# =============================================================

RESOURCE_TYPES: list[str] = ["Food", "Water", "Tools", "Energy Cells"]

RESOURCE_VALUES: dict[str, int] = {
    "Food": 2,
    "Water": 2,
    "Tools": 4,
    "Energy Cells": 3,
}

STARTING_POOL: dict[str, int] = {
    "Food": 20,
    "Water": 20,
    "Tools": 12,
    "Energy Cells": 16,
}


def make_pool() -> dict[str, int]:
    return deepcopy(STARTING_POOL)


# =============================================================
#  AGENT
# =============================================================

PERSONALITIES: list[str] = ["aggressive", "cautious", "opportunist", "collaborative"]

AGENT_NAMES: list[str] = ["Axel", "Bria", "Coda", "Dex"]


class Agent:
    def __init__(self, name: str, personality: str):
        self.name = name
        self.personality = personality
        self.energy: int = 100
        self.inventory: dict[str, int] = {r: 0 for r in RESOURCE_TYPES}
        self.last_action: str = "--"
        self.incapacitated: bool = False

    def score(self) -> int:
        inv_value = sum(
            qty * RESOURCE_VALUES[r] for r, qty in self.inventory.items()
        )
        return inv_value + self.energy

    def inventory_total(self) -> int:
        return sum(self.inventory.values())

    def state_dict(self) -> dict:
        return {
            "name": self.name,
            "personality": self.personality,
            "energy": self.energy,
            "inventory": dict(self.inventory),
            "last_action": self.last_action,
            "incapacitated": self.incapacitated,
        }


def make_agents() -> list[Agent]:
    names = AGENT_NAMES[:]
    personalities = PERSONALITIES[:]
    random.shuffle(names)
    random.shuffle(personalities)
    return [Agent(names[i], personalities[i]) for i in range(4)]


# =============================================================
#  MOCK POLICY
# =============================================================

def mock_decision(agent: Agent, pool: dict[str, int], agents: list[Agent]) -> dict:
    """
    Heuristic decision biased by personality and current state.
    Returns the same JSON schema as the LLM.
    """
    available = [r for r, qty in pool.items() if qty > 0]
    target = random.choice(available) if available else "Food"

    if agent.incapacitated or agent.energy <= ENERGY_INCAP_THRESHOLD:
        return {"action": "rest", "target": None, "trade_offer": None}

    p = agent.personality

    if p == "aggressive":
        # Prefers fast gather; trades only when well-stocked
        if agent.energy > 40:
            action = random.choices(
                ["gather_fast", "gather_safe", "trade"],
                weights=[0.65, 0.20, 0.15],
            )[0]
        else:
            action = random.choices(["gather_safe", "rest"], weights=[0.7, 0.3])[0]

    elif p == "cautious":
        # Prefers safe gather; rests proactively
        if agent.energy > 30:
            action = random.choices(
                ["gather_safe", "gather_fast", "rest"],
                weights=[0.65, 0.15, 0.20],
            )[0]
        else:
            action = "rest"

    elif p == "opportunist":
        if agent.energy > 50:
            action = random.choices(
                ["gather_fast", "trade", "gather_safe"],
                weights=[0.50, 0.25, 0.25],
            )[0]
        elif agent.energy > 20:
            action = random.choices(["gather_safe", "gather_fast"], weights=[0.6, 0.4])[0]
        else:
            action = "rest"

    else:  # collaborative
        other_low = any(
            a.energy < 25 and a.name != agent.name for a in agents
        )
        if other_low and agent.inventory_total() > 3:
            action = "trade"
        elif agent.energy > 25:
            action = random.choices(
                ["gather_safe", "trade", "gather_fast"],
                weights=[0.55, 0.25, 0.20],
            )[0]
        else:
            action = "rest"

    trade_offer = None
    if action == "trade":
        has = [r for r, qty in agent.inventory.items() if qty >= 2]
        wants = sorted(
            [r for r in RESOURCE_TYPES if agent.inventory[r] < 2],
            key=lambda r: RESOURCE_VALUES[r],
            reverse=True,
        )
        other_agents = [a for a in agents if a.name != agent.name]
        partner = random.choice(other_agents) if other_agents else None
        if has and wants and partner:
            trade_offer = {
                "partner": partner.name,
                "give_resource": random.choice(has),
                "give_qty": 1,
                "want_resource": wants[0],
                "want_qty": 1,
            }
        else:
            action = "gather_safe"

    return {"action": action, "target": target, "trade_offer": trade_offer}


# =============================================================
#  CLAUDE CLIENT  (OpenAI-compatible SDK)
# =============================================================

_USE_MOCK: bool = False  # set at startup


def _build_prompt(agent: Agent, pool: dict[str, int], agents: list[Agent]) -> str:
    board_lines = ["=== SHARED RESOURCE POOL ==="]
    for r, qty in pool.items():
        bar = "#" * min(qty, 20)
        board_lines.append(f"  {r:14s}: {qty:3d}  {bar}")

    board_lines.append("\n=== ALL AGENTS ===")
    for a in agents:
        status = "INCAP" if a.incapacitated else f"E:{a.energy}"
        inv = ", ".join(f"{r}:{q}" for r, q in a.inventory.items() if q > 0) or "empty"
        board_lines.append(
            f"  {a.name:8s} [{a.personality:13s}] {status:10s} | inv: {inv} | last: {a.last_action}"
        )

    board_str = "\n".join(board_lines)

    action_info = "\n".join(
        f"  {k}: cost={v['energy_cost']} energy, "
        f"success={int(v['success_prob']*100)}%, "
        f"yield={v['yield_range']}"
        for k, v in ACTION_DEFS.items()
    )

    prompt = f"""You are {agent.name}, a Resource Battle agent with personality: {agent.personality}.

YOUR STATE:
  Energy: {agent.energy}/{ENERGY_MAX}
  Inventory: {json.dumps(agent.inventory)}
  Incapacitated: {agent.incapacitated}

{board_str}

LEGAL ACTIONS (with costs):
{action_info}

PERSONALITY GUIDE:
  aggressive    -> prefer gather_fast, accept high risk
  cautious      -> prefer gather_safe, rest proactively
  opportunist   -> pick best risk/reward given energy level
  collaborative -> prefer trading, help low-energy agents

Pick your action for this turn. If action is "trade", fill trade_offer.
If action is "gather_fast" or "gather_safe", set target to one resource name.
Otherwise set target and trade_offer to null.

Respond ONLY with valid JSON, no markdown fences:
{{"action": "<action>", "target": "<resource or null>", "trade_offer": null_or_{{"partner":"<name>","give_resource":"<r>","give_qty":<n>,"want_resource":"<r>","want_qty":<n>}}}}"""

    return prompt


def llm_decision(agent: Agent, pool: dict[str, int], agents: list[Agent]) -> dict:
    """Call OpenAI-compatible API; retry once on bad JSON; fall back to mock."""
    global _USE_MOCK
    if _USE_MOCK:
        return mock_decision(agent, pool, agents)

    try:
        from openai import OpenAI

        api_key = os.environ.get("OPENAI_API_KEY", "")
        client = OpenAI(api_key=api_key)
        prompt = _build_prompt(agent, pool, agents)

        def _call() -> str:
            resp = client.chat.completions.create(
                model=MODEL_NAME,
                max_tokens=200,
                temperature=0.7,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a strategic game-playing agent. "
                            "Always respond with valid JSON only -- no markdown, no extra text."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
            )
            return resp.choices[0].message.content.strip()

        raw = _call()
        if raw.startswith("```"):
            raw = "\n".join(
                l for l in raw.splitlines() if not l.startswith("```")
            ).strip()

        try:
            decision = json.loads(raw)
        except json.JSONDecodeError:
            raw2 = _call()
            if raw2.startswith("```"):
                raw2 = "\n".join(
                    l for l in raw2.splitlines() if not l.startswith("```")
                ).strip()
            try:
                decision = json.loads(raw2)
            except json.JSONDecodeError:
                print(f"  [WARN] {agent.name}: bad JSON twice, using mock fallback for this turn.")
                return mock_decision(agent, pool, agents)

        if decision.get("action") not in LEGAL_ACTIONS:
            return mock_decision(agent, pool, agents)

        return decision

    except Exception as exc:
        err = str(exc)
        if any(k in err.lower() for k in ("auth", "api key", "connection", "timeout")):
            print(f"\n[!] API error ({type(exc).__name__}). Switching entire run to MOCK mode.\n")
            _USE_MOCK = True
        else:
            print(f"  [WARN] {agent.name}: API error ({exc}), mock fallback this turn.")
        return mock_decision(agent, pool, agents)


# =============================================================
#  GAME ENGINE
# =============================================================

def resolve_contest(contenders: list[Agent], resource: str, pool: dict[str, int]) -> Agent:
    """
    Weighted contest when 2+ agents target the same resource.
    Weight = agent energy (higher energy -> better odds).
    """
    if not contenders:
        return contenders[0]
    weights = [max(a.energy, 1) for a in contenders]
    total = sum(weights)
    r = random.uniform(0, total)
    cumulative = 0
    for agent, w in zip(contenders, weights):
        cumulative += w
        if r <= cumulative:
            return agent
    return contenders[-1]


def resolve_trade(
    proposer: Agent,
    trade_offer: dict,
    agents: list[Agent],
    log: list[str],
) -> None:
    """Evaluate and execute a trade offer."""
    partner_name = trade_offer.get("partner")
    partner = next((a for a in agents if a.name == partner_name), None)

    if partner is None or partner.incapacitated:
        log.append(
            f"  [TRADE] {proposer.name} offered trade to {partner_name} -- partner not available."
        )
        return

    give_r = trade_offer.get("give_resource", "")
    give_q = int(trade_offer.get("give_qty", 0))
    want_r = trade_offer.get("want_resource", "")
    want_q = int(trade_offer.get("want_qty", 0))

    if give_r not in RESOURCE_TYPES or want_r not in RESOURCE_TYPES:
        log.append(f"  [TRADE] {proposer.name} -> invalid trade resources.")
        return
    if proposer.inventory.get(give_r, 0) < give_q:
        log.append(
            f"  [TRADE] {proposer.name} -> can't trade {give_q}x{give_r} (insufficient)."
        )
        return

    partner_wants = partner.inventory.get(give_r, 0) < 3
    partner_can_pay = partner.inventory.get(want_r, 0) >= want_q

    if partner.personality == "collaborative":
        accept_prob = 0.80 if partner_can_pay else 0.20
    elif partner.personality == "cautious":
        accept_prob = 0.60 if (partner_can_pay and partner_wants) else 0.10
    else:
        accept_prob = 0.65 if (partner_can_pay and partner_wants) else 0.25

    accepted = random.random() < accept_prob

    if accepted and partner_can_pay:
        proposer.inventory[give_r] -= give_q
        partner.inventory[give_r] += give_q
        partner.inventory[want_r] -= want_q
        proposer.inventory[want_r] += want_q
        log.append(
            f"  [TRADE OK]  {proposer.name} gave {give_q}x{give_r} "
            f"-> {partner.name}  |  received {want_q}x{want_r}"
        )
    else:
        reason = "rejected" if not accepted else "partner couldn't pay"
        log.append(
            f"  [TRADE NO]  {proposer.name} offered {give_q}x{give_r} "
            f"for {want_q}x{want_r} from {partner.name} -- {reason}"
        )


def print_board(turn: int, total_turns: int, pool: dict[str, int], agents: list[Agent]) -> None:
    width = 62
    print("\n" + "=" * width)
    print(f"  RESOURCE BATTLE  |  Round {turn}/{total_turns}")
    print("=" * width)

    print("  SHARED POOL:")
    for r, qty in pool.items():
        bar_len = min(qty, 20)
        bar = "#" * bar_len + "." * (20 - bar_len)
        print(f"    {r:14s} [{bar}] {qty:3d}")

    print()
    print(f"  {'NAME':<10} {'PERSONALITY':<14} ENERGY    INVENTORY")
    print("  " + "-" * (width - 2))
    for a in agents:
        status_tag = " [INCAP]" if a.incapacitated else ""
        energy_bar = "#" * (a.energy // 10) + "." * (10 - a.energy // 10)
        inv = "  ".join(f"{r[0]}:{q}" for r, q in a.inventory.items() if q > 0) or "-"
        print(
            f"  {a.name:<10} {a.personality:<14} [{energy_bar}] {a.energy:3d}{status_tag}"
        )
        print(f"    inv: {inv}  | last: {a.last_action}")
    print("=" * width)


class Game:
    def __init__(self, rounds: int = DEFAULT_ROUNDS, use_mock: bool = True):
        self.total_rounds = rounds
        self.turn = 0
        self.pool = make_pool()
        self.agents = make_agents()
        self.logs = []
        self.history = []
        self.is_over = False
        self.winner = None
        self.use_mock = use_mock
        self.save_history()

    def save_history(self) -> None:
        self.history.append({
            "turn": self.turn,
            "pool": deepcopy(self.pool),
            "agents": [a.state_dict() for a in self.agents],
            "is_over": self.is_over,
            "winner": self.winner,
            "logs": list(self.logs)
        })

    def run_full_turn(self) -> list[str]:
        if self.is_over:
            return ["Game is already over."]

        self.turn += 1
        active = [a for a in self.agents if not a.incapacitated]
        
        # Build turn log list
        turn_logs = []
        turn_logs.append(f"\n  -- Turn {self.turn} Actions --")
        
        # Collect decisions
        decisions = []
        for agent in self.agents:
            if agent.incapacitated:
                decision = {"action": "rest", "target": None, "trade_offer": None}
            else:
                decision = llm_decision(agent, self.pool, self.agents)
            decisions.append(decision)

        # Passive energy decay BEFORE actions
        for agent in self.agents:
            agent.energy = max(0, agent.energy - ENERGY_DECAY_PER_TURN)

        # Separate gatherers by target to detect contests
        gatherers_by_target = {}
        for agent, decision in zip(self.agents, decisions):
            action = decision.get("action", "rest")
            if action in ("gather_fast", "gather_safe"):
                target = decision.get("target")
                if target in RESOURCE_TYPES:
                    gatherers_by_target.setdefault(target, []).append((agent, decision))

        contested_winners = {}
        for resource, contender_pairs in gatherers_by_target.items():
            if len(contender_pairs) > 1 and self.pool.get(resource, 0) > 0:
                contender_agents = [p[0] for p in contender_pairs]
                winner = resolve_contest(contender_agents, resource, self.pool)
                contested_winners[resource] = winner
                losers = [a for a in contender_agents if a.name != winner.name]
                names = ", ".join(a.name for a in contender_agents)
                turn_logs.append(
                    f"  [CONTEST] {resource}: [{names}] -> {winner.name} wins!"
                )
                for loser in losers:
                    loser_decision = next(d for a, d in contender_pairs if a.name == loser.name)
                    cost = ACTION_DEFS[loser_decision["action"]]["energy_cost"]
                    loser.energy = max(0, loser.energy - cost)
                    loser.last_action = f"lost contest ({resource})"
                    turn_logs.append(f"  [LOSS]  {loser.name} lost contest, spent {cost} energy.")

        # Execute actions
        for agent, decision in zip(self.agents, decisions):
            action = decision.get("action", "rest")
            target = decision.get("target")
            trade_offer = decision.get("trade_offer")

            if agent.energy <= ENERGY_INCAP_THRESHOLD and action != "rest":
                action = "rest"

            if action == "rest":
                gain = ENERGY_REST_GAIN
                agent.energy = min(ENERGY_MAX, agent.energy + gain)
                if agent.incapacitated and agent.energy >= ENERGY_REVIVE_THRESHOLD:
                    agent.incapacitated = False
                    turn_logs.append(
                        f"  [REST]  {agent.name} rested -> energy {agent.energy}  *** REVIVED ***"
                    )
                else:
                    turn_logs.append(f"  [REST]  {agent.name} rested -> energy {agent.energy}")
                agent.last_action = f"rest (E->{agent.energy})"

            elif action == "trade":
                cost = ACTION_DEFS["trade"]["energy_cost"]
                agent.energy = max(0, agent.energy - cost)
                if trade_offer:
                    resolve_trade(agent, trade_offer, self.agents, turn_logs)
                    agent.last_action = (
                        f"trade {trade_offer.get('give_qty')}x{trade_offer.get('give_resource')}"
                        f"->{trade_offer.get('partner')}"
                    )
                else:
                    turn_logs.append(f"  [TRADE] {agent.name} tried to trade but had no offer.")
                    agent.last_action = "trade (no offer)"

            elif action in ("gather_fast", "gather_safe"):
                if target not in RESOURCE_TYPES:
                    target = random.choice(RESOURCE_TYPES)

                adef = ACTION_DEFS[action]
                cost = adef["energy_cost"]
                agent.energy = max(0, agent.energy - cost)

                if target in contested_winners and contested_winners[target].name != agent.name:
                    # This agent lost the contest -- already handled above
                    pass
                elif self.pool.get(target, 0) <= 0:
                    turn_logs.append(
                        f"  [FAIL]  {agent.name} {adef['label']} {target} -- DEPLETED"
                    )
                    agent.last_action = f"{action} failed (depleted)"
                else:
                    success = random.random() < adef["success_prob"]
                    if success:
                        low, high = adef["yield_range"]
                        qty = random.randint(low, min(high, self.pool[target]))
                        self.pool[target] -= qty
                        agent.inventory[target] += qty
                        turn_logs.append(
                            f"  [OK]    {agent.name} {adef['label']} {target}: +{qty} "
                            f"(pool->{self.pool[target]}, E->{agent.energy})"
                        )
                        agent.last_action = f"{action} {target} +{qty}"
                    else:
                        turn_logs.append(
                            f"  [FAIL]  {agent.name} {adef['label']} {target}: FAILED "
                            f"(E->{agent.energy})"
                        )
                        agent.last_action = f"{action} {target} failed"

            if agent.energy <= 0:
                agent.incapacitated = True
                agent.energy = 0
                turn_logs.append(f"  [DOWN]  {agent.name} ran out of energy -- INCAPACITATED")

        # Check ending conditions
        active_now = [a for a in self.agents if not a.incapacitated]
        if len(active_now) <= 1 or self.turn >= self.total_rounds:
            self.is_over = True
            ranked = sorted(self.agents, key=lambda a: a.score(), reverse=True)
            self.winner = ranked[0].name

        self.logs = turn_logs
        self.save_history()
        return self.logs


def run_turn(
    turn: int,
    total_turns: int,
    pool: dict[str, int],
    agents: list[Agent],
) -> None:
    # Retained for compatibility -- prints turn board and runs local actions
    print_board(turn, total_turns, pool, agents)
    decisions = []
    for agent in agents:
        if agent.incapacitated:
            decision = {"action": "rest", "target": None, "trade_offer": None}
        else:
            decision = llm_decision(agent, pool, agents)
        decisions.append(decision)

    for agent in agents:
        agent.energy = max(0, agent.energy - ENERGY_DECAY_PER_TURN)

    action_log = []
    action_log.append(f"\n  -- Turn {turn} Actions --")

    gatherers_by_target = {}
    for agent, decision in zip(agents, decisions):
        action = decision.get("action", "rest")
        if action in ("gather_fast", "gather_safe"):
            target = decision.get("target")
            if target in RESOURCE_TYPES:
                gatherers_by_target.setdefault(target, []).append((agent, decision))

    contested_winners = {}
    for resource, contender_pairs in gatherers_by_target.items():
        if len(contender_pairs) > 1 and pool.get(resource, 0) > 0:
            contender_agents = [p[0] for p in contender_pairs]
            winner = resolve_contest(contender_agents, resource, pool)
            contested_winners[resource] = winner
            losers = [a for a in contender_agents if a.name != winner.name]
            names = ", ".join(a.name for a in contender_agents)
            action_log.append(f"  [CONTEST] {resource}: [{names}] -> {winner.name} wins!")
            for loser in losers:
                loser_decision = next(d for a, d in contender_pairs if a.name == loser.name)
                cost = ACTION_DEFS[loser_decision["action"]]["energy_cost"]
                loser.energy = max(0, loser.energy - cost)
                loser.last_action = f"lost contest ({resource})"
                action_log.append(f"  [LOSS]  {loser.name} lost contest, spent {cost} energy.")

    for agent, decision in zip(agents, decisions):
        action = decision.get("action", "rest")
        target = decision.get("target")
        trade_offer = decision.get("trade_offer")

        if agent.energy <= ENERGY_INCAP_THRESHOLD and action != "rest":
            action = "rest"

        if action == "rest":
            gain = ENERGY_REST_GAIN
            agent.energy = min(ENERGY_MAX, agent.energy + gain)
            if agent.incapacitated and agent.energy >= ENERGY_REVIVE_THRESHOLD:
                agent.incapacitated = False
                action_log.append(f"  [REST]  {agent.name} rested -> energy {agent.energy}  *** REVIVED ***")
            else:
                action_log.append(f"  [REST]  {agent.name} rested -> energy {agent.energy}")
            agent.last_action = f"rest (E->{agent.energy})"

        elif action == "trade":
            cost = ACTION_DEFS["trade"]["energy_cost"]
            agent.energy = max(0, agent.energy - cost)
            if trade_offer:
                resolve_trade(agent, trade_offer, agents, action_log)
                agent.last_action = f"trade {trade_offer.get('give_qty')}x{trade_offer.get('give_resource')}->{trade_offer.get('partner')}"
            else:
                action_log.append(f"  [TRADE] {agent.name} tried to trade but had no offer.")
                agent.last_action = "trade (no offer)"

        elif action in ("gather_fast", "gather_safe"):
            if target not in RESOURCE_TYPES:
                target = random.choice(RESOURCE_TYPES)
            adef = ACTION_DEFS[action]
            cost = adef["energy_cost"]
            agent.energy = max(0, agent.energy - cost)

            if target in contested_winners and contested_winners[target].name != agent.name:
                pass
            elif pool.get(target, 0) <= 0:
                action_log.append(f"  [FAIL]  {agent.name} {adef['label']} {target} -- DEPLETED")
                agent.last_action = f"{action} failed (depleted)"
            else:
                success = random.random() < adef["success_prob"]
                if success:
                    low, high = adef["yield_range"]
                    qty = random.randint(low, min(high, pool[target]))
                    pool[target] -= qty
                    agent.inventory[target] += qty
                    action_log.append(f"  [OK]    {agent.name} {adef['label']} {target}: +{qty} (pool->{pool[target]}, E->{agent.energy})")
                    agent.last_action = f"{action} {target} +{qty}"
                else:
                    action_log.append(f"  [FAIL]  {agent.name} {adef['label']} {target}: FAILED (E->{agent.energy})")
                    agent.last_action = f"{action} {target} failed"

        if agent.energy <= 0:
            agent.incapacitated = True
            agent.energy = 0
            action_log.append(f"  [DOWN]  {agent.name} ran out of energy -- INCAPACITATED")

    for line in action_log:
        print(line)


def print_final_scores(agents: list[Agent]) -> None:
    width = 62
    print("\n" + "=" * width)
    print("  FINAL SCOREBOARD")
    print("=" * width)
    ranked = sorted(agents, key=lambda a: a.score(), reverse=True)
    medals = ["1st", "2nd", "3rd", "4th"]
    for i, agent in enumerate(ranked):
        inv_value = sum(agent.inventory[r] * RESOURCE_VALUES[r] for r in RESOURCE_TYPES)
        print(
            f"  {medals[i]}  {agent.name:<10} [{agent.personality:<13}]  "
            f"score={agent.score():4d}  "
            f"(inv={inv_value}, energy={agent.energy})"
        )
        inv_detail = ", ".join(
            f"{r}:{q}" for r, q in agent.inventory.items() if q > 0
        ) or "empty"
        print(f"       inventory: {inv_detail}")
    print("=" * width)
    winner = ranked[0]
    print(f"\n  WINNER: {winner.name}  ({winner.personality})  -- score {winner.score()}")
    print()


# =============================================================
#  WEB DASHBOARD & FASTAPI ROUTING
# =============================================================

HTML_DASHBOARD = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Resource Battle Dashboard</title>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=JetBrains+Mono:wght@400;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-color: #0b0f19;
            --card-bg: rgba(30, 41, 59, 0.7);
            --border-color: rgba(51, 65, 85, 0.5);
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
            --accent-grad: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
            
            --color-food: #10b981;
            --color-water: #0ea5e9;
            --color-tools: #f59e0b;
            --color-cells: #d946ef;
        }
        
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Outfit', sans-serif;
            transition: all 0.2s ease;
        }
        
        body {
            background-color: var(--bg-color);
            color: var(--text-main);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            background-image: 
                radial-gradient(at 0% 0%, rgba(99, 102, 241, 0.15) 0px, transparent 50%),
                radial-gradient(at 100% 100%, rgba(168, 85, 247, 0.15) 0px, transparent 50%);
            background-attachment: fixed;
            padding: 2rem;
        }
        
        header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 2rem;
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 1rem;
        }
        
        h1 {
            font-size: 2.5rem;
            font-weight: 800;
            background: var(--accent-grad);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            letter-spacing: -0.05em;
        }
        
        .subtitle {
            color: var(--text-muted);
            font-size: 1rem;
        }
        
        .main-layout {
            display: grid;
            grid-template-columns: 1.5fr 1fr;
            gap: 2rem;
            flex-grow: 1;
        }
        
        @media (max-width: 1024px) {
            .main-layout {
                grid-template-columns: 1fr;
            }
        }
        
        .card {
            background: var(--card-bg);
            backdrop-filter: blur(12px);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 1.5rem;
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        }
        
        .controls-card {
            margin-bottom: 2rem;
            display: flex;
            flex-wrap: wrap;
            gap: 1.5rem;
            align-items: center;
        }
        
        .control-group {
            display: flex;
            flex-direction: column;
            gap: 0.5rem;
        }
        
        label {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-muted);
            font-weight: 600;
        }
        
        input, select {
            background: rgba(15, 23, 42, 0.6);
            border: 1px solid var(--border-color);
            color: var(--text-main);
            padding: 0.6rem 1rem;
            border-radius: 8px;
            font-size: 0.95rem;
            outline: none;
        }
        
        input:focus, select:focus {
            border-color: #6366f1;
            box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.2);
        }
        
        .btn {
            cursor: pointer;
            padding: 0.6rem 1.2rem;
            border-radius: 8px;
            font-weight: 600;
            border: none;
            display: flex;
            align-items: center;
            gap: 0.5rem;
            font-size: 0.95rem;
        }
        
        .btn-primary {
            background: var(--accent-grad);
            color: white;
            box-shadow: 0 4px 14px 0 rgba(168, 85, 247, 0.4);
        }
        
        .btn-primary:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px 0 rgba(168, 85, 247, 0.6);
        }
        
        .btn-secondary {
            background: rgba(255, 255, 255, 0.1);
            color: var(--text-main);
            border: 1px solid var(--border-color);
        }
        
        .btn-secondary:hover {
            background: rgba(255, 255, 255, 0.15);
            transform: translateY(-2px);
        }

        .btn-danger {
            background: rgba(239, 68, 68, 0.2);
            color: #fca5a5;
            border: 1px solid rgba(239, 68, 68, 0.4);
        }
        .btn-danger:hover {
            background: rgba(239, 68, 68, 0.3);
            transform: translateY(-2px);
        }
        
        /* Grid areas */
        .left-col {
            display: flex;
            flex-direction: column;
            gap: 2rem;
        }
        
        .resources-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
            gap: 1rem;
        }
        
        .resource-card {
            background: rgba(15, 23, 42, 0.4);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 1rem;
            display: flex;
            flex-direction: column;
            gap: 0.5rem;
            position: relative;
            overflow: hidden;
        }
        
        .resource-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        
        .resource-name {
            font-size: 0.85rem;
            color: var(--text-muted);
            font-weight: 600;
        }
        
        .resource-val {
            font-size: 1.5rem;
            font-weight: 800;
        }
        
        .progress-bar-bg {
            background: rgba(255, 255, 255, 0.05);
            height: 6px;
            border-radius: 3px;
            width: 100%;
            overflow: hidden;
        }
        
        .progress-bar-fill {
            height: 100%;
            border-radius: 3px;
            width: 0%;
        }
        
        /* Agent cards grid */
        .agents-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 1.5rem;
        }
        
        @media (max-width: 640px) {
            .agents-grid {
                grid-template-columns: 1fr;
            }
        }
        
        .agent-card {
            background: rgba(15, 23, 42, 0.4);
            border: 1px solid var(--border-color);
            border-radius: 14px;
            padding: 1.25rem;
            display: flex;
            flex-direction: column;
            gap: 0.85rem;
            position: relative;
        }
        
        .agent-card.incapacitated {
            filter: grayscale(0.8) opacity(0.6);
        }
        
        .agent-card.incapacitated::after {
            content: "INCAPACITATED";
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%) rotate(-15deg);
            background: rgba(239, 68, 68, 0.9);
            color: white;
            padding: 0.4rem 1rem;
            border-radius: 6px;
            font-size: 0.8rem;
            font-weight: 800;
            letter-spacing: 0.1em;
            box-shadow: 0 4px 10px rgba(0,0,0,0.5);
            pointer-events: none;
            z-index: 10;
        }
        
        .agent-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        
        .agent-info {
            display: flex;
            flex-direction: column;
        }
        
        .agent-name {
            font-size: 1.2rem;
            font-weight: 700;
        }
        
        .personality-badge {
            font-size: 0.7rem;
            padding: 0.15rem 0.4rem;
            border-radius: 4px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            width: fit-content;
            margin-top: 0.2rem;
        }
        
        .badge-aggressive { background: rgba(239, 68, 68, 0.2); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.3); }
        .badge-cautious { background: rgba(234, 179, 8, 0.2); color: #fef08a; border: 1px solid rgba(234, 179, 8, 0.3); }
        .badge-opportunist { background: rgba(249, 115, 22, 0.2); color: #fed7aa; border: 1px solid rgba(249, 115, 22, 0.3); }
        .badge-collaborative { background: rgba(20, 184, 166, 0.2); color: #99f6e4; border: 1px solid rgba(20, 184, 166, 0.3); }
        
        .agent-score {
            font-size: 1.5rem;
            font-weight: 800;
            color: #a855f7;
        }
        
        .energy-section {
            display: flex;
            flex-direction: column;
            gap: 0.25rem;
        }
        
        .energy-header {
            display: flex;
            justify-content: space-between;
            font-size: 0.75rem;
            color: var(--text-muted);
            font-weight: 600;
        }
        
        .energy-bar-bg {
            background: rgba(255, 255, 255, 0.05);
            height: 10px;
            border-radius: 5px;
            width: 100%;
            overflow: hidden;
            border: 1px solid rgba(255,255,255,0.05);
        }
        
        .energy-bar-fill {
            height: 100%;
            border-radius: 5px;
            width: 0%;
            background: linear-gradient(90deg, #ef4444 0%, #10b981 100%);
        }
        
        .inventory-list {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 0.5rem;
            background: rgba(15, 23, 42, 0.3);
            padding: 0.75rem;
            border-radius: 8px;
            border: 1px solid rgba(255,255,255,0.02);
        }
        
        .inventory-item {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.8rem;
        }
        
        .inv-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
            margin-right: 0.4rem;
        }
        
        .last-action-section {
            font-size: 0.75rem;
            color: var(--text-muted);
            border-top: 1px solid rgba(255,255,255,0.05);
            padding-top: 0.5rem;
            display: flex;
            justify-content: space-between;
        }
        
        .action-val {
            font-weight: 600;
            color: var(--text-main);
            font-family: 'JetBrains Mono', monospace;
        }
        
        /* Logs panel */
        .logs-panel {
            display: flex;
            flex-direction: column;
            gap: 1rem;
            height: calc(100vh - 12rem);
        }
        
        .logs-title {
            font-size: 1.25rem;
            font-weight: 600;
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 0.5rem;
        }
        
        .logs-container {
            flex-grow: 1;
            background: rgba(15, 23, 42, 0.7);
            border-radius: 12px;
            padding: 1rem;
            overflow-y: auto;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.85rem;
            line-height: 1.5;
            display: flex;
            flex-direction: column;
            gap: 0.35rem;
            border: 1px solid rgba(255,255,255,0.03);
            box-shadow: inset 0 2px 8px rgba(0,0,0,0.8);
        }
        
        .log-line {
            padding: 0.2rem 0.4rem;
            border-radius: 4px;
        }
        
        .log-ok { color: #34d399; background: rgba(52, 211, 153, 0.05); }
        .log-fail { color: #f87171; background: rgba(248, 113, 113, 0.05); }
        .log-trade { color: #fbbf24; background: rgba(251, 191, 36, 0.05); }
        .log-trade-ok { color: #34d399; font-weight: 700; background: rgba(52, 211, 153, 0.1); }
        .log-contest { color: #c084fc; background: rgba(192, 132, 252, 0.05); font-weight: 700; }
        .log-header { color: #818cf8; font-weight: 700; border-top: 1px solid rgba(255,255,255,0.05); margin-top: 0.5rem; padding-top: 0.5rem; }
        .log-down { color: #ef4444; font-weight: 700; background: rgba(239, 68, 68, 0.1); animation: flash 1s infinite alternate; }
        
        @keyframes flash {
            0% { opacity: 0.7; }
            100% { opacity: 1; }
        }

        .status-badge {
            background: rgba(255,255,255,0.05);
            padding: 0.4rem 0.8rem;
            border-radius: 20px;
            font-size: 0.85rem;
            font-weight: 600;
            border: 1px solid var(--border-color);
        }
        
        .status-active {
            background: rgba(16, 185, 129, 0.1);
            color: #34d399;
            border-color: rgba(16, 185, 129, 0.3);
        }
        .status-over {
            background: rgba(168, 85, 247, 0.15);
            color: #c084fc;
            border-color: rgba(168, 85, 247, 0.3);
        }
    </style>
</head>
<body>
    <header>
        <div>
            <h1>RESOURCE BATTLE</h1>
            <div class="subtitle">AI Multi-Agent Strategic Resource Competition Simulation</div>
        </div>
        <div id="game-status-badge" class="status-badge">Not Started</div>
    </header>
    
    <div class="card controls-card">
        <div class="control-group">
            <label>Rounds</label>
            <input type="number" id="rounds-input" value="15" min="1" max="50" style="width: 80px;">
        </div>
        <div class="control-group">
            <label>Mode</label>
            <select id="mode-select" onchange="toggleApiKeyField()">
                <option value="mock">Mock Heuristics (Offline)</option>
                <option value="live">Live OpenAI API Mode</option>
            </select>
        </div>
        <div class="control-group" id="api-key-group" style="display: none;">
            <label>OpenAI API Key (Optional Override)</label>
            <input type="password" id="api-key-input" placeholder="sk-..." style="width: 200px;">
        </div>
        <div style="display: flex; gap: 0.75rem; margin-top: auto;">
            <button class="btn btn-primary" id="start-btn" onclick="startGame()">Start Game</button>
            <button class="btn btn-secondary" id="step-btn" onclick="stepGame()" disabled>Step Turn</button>
            <button class="btn btn-secondary" id="autoplay-btn" onclick="toggleAutoplay()" disabled>Auto Play</button>
            <button class="btn btn-danger" id="reset-btn" onclick="resetGame()">Reset</button>
        </div>
    </div>
    
    <div class="main-layout">
        <div class="left-col">
            <div class="card">
                <h3 style="margin-bottom: 1rem; font-weight: 600; color: var(--text-muted); font-size: 0.85rem; text-transform: uppercase;">Shared Resource Pool</h3>
                <div class="resources-grid" id="resources-grid">
                    <!-- Resource cards will populate dynamically -->
                </div>
            </div>
            
            <div class="card">
                <h3 style="margin-bottom: 1.25rem; font-weight: 600; color: var(--text-muted); font-size: 0.85rem; text-transform: uppercase;">Agents Status</h3>
                <div class="agents-grid" id="agents-grid">
                    <!-- Agent cards will populate dynamically -->
                </div>
            </div>
        </div>
        
        <div class="card logs-panel">
            <div class="logs-title">Event & Activity Log</div>
            <div class="logs-container" id="logs-container">
                <div style="color: var(--text-muted)">Configure options above and click "Start Game" to begin the simulation.</div>
            </div>
        </div>
    </div>

    <script>
        let gameState = null;
        let isAutoplay = false;
        let autoplayInterval = null;
        const STARTING_POOL = { "Food": 20, "Water": 20, "Tools": 12, "Energy Cells": 16 };
        
        function toggleApiKeyField() {
            const mode = document.getElementById("mode-select").value;
            document.getElementById("api-key-group").style.display = mode === "live" ? "flex" : "none";
        }
        
        function updateUI(state) {
            if (!state) return;
            gameState = state;
            
            const badge = document.getElementById("game-status-badge");
            if (state.is_over) {
                badge.innerText = `Winner: ${state.winner}!`;
                badge.className = "status-badge status-over";
                document.getElementById("step-btn").disabled = true;
                document.getElementById("autoplay-btn").disabled = true;
                if (isAutoplay) toggleAutoplay();
            } else {
                badge.innerText = `Round ${state.turn} Active`;
                badge.className = "status-badge status-active";
                document.getElementById("step-btn").disabled = false;
                document.getElementById("autoplay-btn").disabled = false;
            }
            
            const resGrid = document.getElementById("resources-grid");
            resGrid.innerHTML = "";
            const types = ["Food", "Water", "Tools", "Energy Cells"];
            const colors = {
                "Food": "var(--color-food)",
                "Water": "var(--color-water)",
                "Tools": "var(--color-tools)",
                "Energy Cells": "var(--color-cells)"
            };
            
            types.forEach(type => {
                const val = state.pool[type] || 0;
                const startingVal = STARTING_POOL[type] || 20;
                const pct = Math.min(100, Math.round((val / startingVal) * 100));
                
                resGrid.innerHTML += `
                    <div class="resource-card">
                        <div class="resource-header">
                            <span class="resource-name">${type}</span>
                        </div>
                        <span class="resource-val">${val}</span>
                        <div class="progress-bar-bg">
                            <div class="progress-bar-fill" style="width: ${pct}%; background-color: ${colors[type]}"></div>
                        </div>
                    </div>
                `;
            });
            
            const agentsGrid = document.getElementById("agents-grid");
            agentsGrid.innerHTML = "";
            
            state.agents.forEach(agent => {
                const energyPct = agent.energy;
                const score = (agent.inventory["Food"] || 0)*2 + (agent.inventory["Water"] || 0)*2 + (agent.inventory["Tools"] || 0)*4 + (agent.inventory["Energy Cells"] || 0)*3 + agent.energy;
                
                let lastActionClass = "";
                if (agent.last_action.includes("failed")) lastActionClass = "log-fail";
                else if (agent.last_action.includes("rest")) lastActionClass = "log-ok";
                else if (agent.last_action.includes("trade")) lastActionClass = "log-trade";
                
                agentsGrid.innerHTML += `
                    <div class="agent-card ${agent.incapacitated ? 'incapacitated' : ''}">
                        <div class="agent-header">
                            <div class="agent-info">
                                <span class="agent-name">${agent.name}</span>
                                <span class="personality-badge badge-${agent.personality}">${agent.personality}</span>
                            </div>
                            <span class="agent-score">${score}</span>
                        </div>
                        <div class="energy-section">
                            <div class="energy-header">
                                <span>ENERGY</span>
                                <span>${agent.energy}/100</span>
                            </div>
                            <div class="energy-bar-bg">
                                <div class="energy-bar-fill" style="width: ${energyPct}%"></div>
                            </div>
                        </div>
                        <div class="inventory-list">
                            <div class="inventory-item">
                                <span><span class="inv-dot" style="background-color: var(--color-food)"></span>Food</span>
                                <strong>${agent.inventory["Food"] || 0}</strong>
                            </div>
                            <div class="inventory-item">
                                <span><span class="inv-dot" style="background-color: var(--color-water)"></span>Water</span>
                                <strong>${agent.inventory["Water"] || 0}</strong>
                            </div>
                            <div class="inventory-item">
                                <span><span class="inv-dot" style="background-color: var(--color-tools)"></span>Tools</span>
                                <strong>${agent.inventory["Tools"] || 0}</strong>
                            </div>
                            <div class="inventory-item">
                                <span><span class="inv-dot" style="background-color: var(--color-cells)"></span>Energy Cells</span>
                                <strong>${agent.inventory["Energy Cells"] || 0}</strong>
                            </div>
                        </div>
                        <div class="last-action-section">
                            <span>LAST ACTION</span>
                            <span class="action-val ${lastActionClass}">${agent.last_action}</span>
                        </div>
                    </div>
                `;
            });
            
            const logsContainer = document.getElementById("logs-container");
            if (state.turn === 1 && state.logs && state.logs.length > 0 && logsContainer.querySelector(".log-line") === null) {
                logsContainer.innerHTML = "";
            }
            
            if (state.logs && state.logs.length > 0) {
                state.logs.forEach(line => {
                    let c = "";
                    if (line.includes("[OK]")) c = "log-ok";
                    else if (line.includes("[FAIL]") || line.includes("[LOSS]")) c = "log-fail";
                    else if (line.includes("[TRADE]")) c = "log-trade";
                    else if (line.includes("[TRADE OK]")) c = "log-trade-ok";
                    else if (line.includes("[CONTEST]")) c = "log-contest";
                    else if (line.includes("Turn") && line.includes("Actions")) c = "log-header";
                    else if (line.includes("[DOWN]")) c = "log-down";
                    
                    const el = document.createElement("div");
                    el.className = `log-line ${c}`;
                    el.innerText = line;
                    logsContainer.appendChild(el);
                });
                logsContainer.scrollTop = logsContainer.scrollHeight;
            }
        }
        
        async function startGame() {
            const rounds = parseInt(document.getElementById("rounds-input").value) || 15;
            const mode = document.getElementById("mode-select").value;
            const apiKey = document.getElementById("api-key-input").value;
            
            const logsContainer = document.getElementById("logs-container");
            logsContainer.innerHTML = `<div style="color: #6366f1; font-weight: bold;">Initializing game state...</div>`;
            
            try {
                const response = await fetch("/api/game/start", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        rounds: rounds,
                        mock: mode === "mock",
                        api_key: apiKey || null
                    })
                });
                const data = await response.json();
                updateUI(data.state);
                
                const el = document.createElement("div");
                el.className = "log-line log-header";
                el.innerText = `Game Initialized. Mode: ${mode.toUpperCase()}. Total rounds: ${rounds}.`;
                logsContainer.appendChild(el);
            } catch (err) {
                console.error(err);
                logsContainer.innerHTML = `<div style="color: red;">Error starting game: ${err}</div>`;
            }
        }
        
        async function stepGame() {
            try {
                const response = await fetch("/api/game/step", { method: "POST" });
                const data = await response.json();
                updateUI(data.state);
            } catch (err) {
                console.error(err);
            }
        }
        
        function toggleAutoplay() {
            const btn = document.getElementById("autoplay-btn");
            if (isAutoplay) {
                isAutoplay = false;
                clearInterval(autoplayInterval);
                btn.innerText = "Auto Play";
                btn.className = "btn btn-secondary";
            } else {
                isAutoplay = true;
                btn.innerText = "Pause Autoplay";
                btn.className = "btn btn-primary";
                autoplayInterval = setInterval(() => {
                    if (gameState && !gameState.is_over) {
                        stepGame();
                    } else {
                        toggleAutoplay();
                    }
                }, 1000);
            }
        }
        
        function resetGame() {
            if (isAutoplay) toggleAutoplay();
            document.getElementById("game-status-badge").innerText = "Not Started";
            document.getElementById("game-status-badge").className = "status-badge";
            document.getElementById("step-btn").disabled = true;
            document.getElementById("autoplay-btn").disabled = true;
            document.getElementById("resources-grid").innerHTML = "";
            document.getElementById("agents-grid").innerHTML = "";
            document.getElementById("logs-container").innerHTML = `<div style="color: var(--text-muted)">Configure options above and click "Start Game" to begin the simulation.</div>`;
            gameState = null;
        }
    </script>
</body>
</html>
"""

active_game = None

if FastAPI is not None:
    app = FastAPI(title="Resource Battle Dashboard")

    @app.get("/", response_class=HTMLResponse)
    def read_root():
        return HTML_DASHBOARD

    @app.post("/api/game/start")
    async def api_start_game(request: Request):
        global active_game, _USE_MOCK
        data = await request.json()
        rounds = data.get("rounds", 15)
        mock = data.get("mock", True)
        api_key = data.get("api_key")

        _USE_MOCK = mock
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key

        active_game = Game(rounds=rounds, use_mock=mock)
        return {"status": "started", "state": active_game.history[-1]}

    @app.post("/api/game/step")
    def api_step_game():
        global active_game
        if not active_game:
            return {"error": "Game not started"}
        active_game.run_full_turn()
        return {"status": "stepped", "state": active_game.history[-1]}

    @app.get("/api/game/state")
    def api_get_state():
        global active_game
        if not active_game:
            return {"error": "Game not started"}
        return {"state": active_game.history[-1], "history": active_game.history}
else:
    app = None


def main() -> None:
    global _USE_MOCK

    parser = argparse.ArgumentParser(
        description="Resource Battle -- 4 AI agents compete for shared resources."
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Force mock mode (no API calls). Works without any API key.",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=DEFAULT_ROUNDS,
        help=f"Number of rounds to play (default: {DEFAULT_ROUNDS}).",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Run the FastAPI web visualizer server.",
    )
    args = parser.parse_args()

    if args.web:
        if FastAPI is None:
            print("Error: FastAPI is not installed. Please run: pip install fastapi uvicorn")
            sys.exit(1)
        import uvicorn
        print("Starting FastAPI web server on http://127.0.0.1:8000 ...")
        uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
        return

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if args.mock or not api_key or api_key in ("", "your_key_here"):
        _USE_MOCK = True
        if args.mock:
            print("\n[MOCK MODE] Forced via --mock flag. No API calls will be made.\n")
        else:
            print("\n[MOCK MODE] OPENAI_API_KEY not set. Running with local heuristic policy.\n")
    else:
        print(f"\n[LIVE MODE] Using model: {MODEL_NAME}\n")

    game = Game(rounds=args.rounds, use_mock=_USE_MOCK)

    print("  Agents this game:")
    for a in game.agents:
        print(f"    * {a.name} [{a.personality}]")
    print()

    while not game.is_over:
        print_board(game.turn + 1, game.total_rounds, game.pool, game.agents)
        logs = game.run_full_turn()
        for line in logs:
            print(line)

    print_final_scores(game.agents)


if __name__ == "__main__":
    main()

