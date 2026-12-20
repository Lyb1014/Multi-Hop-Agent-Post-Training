"""Outcome-gated scoring for pre-judged rollouts. No model or network calls."""

from collections import defaultdict, deque
from statistics import mean, stdev
import json
import sys


def coverage(rubrics, entities, support):
    """Count supported criteria by reachability from predicted E0."""
    ids = {r["id"] for r in rubrics}
    if not ids or len(ids) != len(rubrics):
        raise ValueError("Expected distinct, nonempty rubric IDs")
    by_slot = defaultdict(set)
    slots = {}
    for r in rubrics:
        key = r["id"]
        ends = set(r["entity_slots"])
        if not ends:
            raise ValueError("Criterion without slots")
        if support.get(key) and all(
            isinstance(entities.get(e), str) and entities[e].strip() for e in ends
        ):
            slots[key] = ends
            for e in ends:
                by_slot[e].add(key)
    reached = set()
    queue = deque(["E0"])
    while queue:
        for key in by_slot[queue.popleft()] - reached:
            reached.add(key)
            queue.extend(slots[key])
    return len(reached) / len(ids)


def gated(outcome, connected, group_max):
    """Scale connected coverage within a question before outcome gating."""
    if outcome not in (0, 1) or not 0 <= connected <= group_max <= 1:
        raise ValueError("Invalid outcome or group coverage")
    relative = connected / group_max if group_max else 0.0
    return outcome * (0.7 + 0.3 * relative)


def advantages(values):
    mu, sd = mean(values), stdev(values)
    return [(x - mu) / (sd + 1e-6) for x in values]


def replay(group):
    """Reuse archived verdicts. No access to gold labels from the actor."""
    rubrics = group["native_rl_record"]["rubrics"]
    tr = {t["id"]: t for t in group["entire_group_trajectories"]}
    rows = group["entire_group_scores"]["scores"]
    if len(rows) != 8 or len(tr) != 8 or {r["rollout_id"] for r in rows} != set(tr):
        raise ValueError("Expected one matched group of eight")
    top = max(r["process"] for r in rows)
    out = []
    for r in rows:
        if r["status"] != "answered":
            raise ValueError("Diagnostic restricted to completed groups")
        support = {k: v["supported"] for k, v in r["rubric_details"].items()}
        c = coverage(rubrics, r["entities"], support)
        value = gated(r["outcome"], c, top)
        if abs(c - r["process"]) > 1e-7 or abs(value - r["reward"]) > 1e-7:
            raise ValueError("Historical score mismatch")
        out.append(dict(outcome=r["outcome"], coverage=c, reward=value))
    for x, a in zip(out, advantages([x["reward"] for x in out])):
        x["grpo_advantage"] = a
    return out


if __name__ == "__main__":
    for path in sys.argv[1:]:
        with open(path) as f:
            print(json.dumps(replay(json.load(f)), indent=2))
