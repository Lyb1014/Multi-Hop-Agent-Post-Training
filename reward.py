"""Two scoring rules for pre-judged rollouts. No model or network calls."""

from collections import defaultdict, deque
from statistics import mean, stdev
import json
import re
import sys


def coverage(rubrics, entities, support):
    """Partition supported criteria by reachability from predicted E0."""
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
    return len(reached) / len(ids), (len(slots) - len(reached)) / len(ids)


def well_formed(text):
    """Check the two nonempty sections, independent of factual correctness."""
    m = re.fullmatch(
        r"\s*Answer:[ \t]*(.*?)\n\s*Evidence:[ \t]*(.*)", text, re.I | re.S
    )
    return int(
        bool(
            m
            and all(v.strip() for v in m.groups())
            and len(re.findall(r"(?im)^\s*(?:Answer|Evidence):", text)) == 2
        )
    )


def proposed(o, c, d, f):
    if (
        o not in (0, 1)
        or f not in (0, 1)
        or not (0 <= c <= 1 and 0 <= d <= 1 and c + d <= 1)
    ):
        raise ValueError("Invalid component")
    return 0.6 * o + 0.2 * c + 0.1 * d + 0.1 * f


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
        t = tr[r["rollout_id"]]
        support = {k: v["supported"] for k, v in r["rubric_details"].items()}
        c, d = coverage(rubrics, r["entities"], support)
        f = well_formed(t["answer"])
        o = r["outcome"]
        old = o * (0.7 + 0.3 * (c / top if top else 0))
        if abs(c - r["process"]) > 1e-7 or abs(old - r["reward"]) > 1e-7:
            raise ValueError("Historical score mismatch")
        out.append(dict(O=o, C=c, D=d, F=f, trained=old, proposal=proposed(o, c, d, f)))
    for key in ["trained", "proposal"]:
        for x, a in zip(out, advantages([x[key] for x in out])):
            x[key + "_advantage"] = a
    return out


if __name__ == "__main__":
    for path in sys.argv[1:]:
        with open(path) as f:
            print(json.dumps(replay(json.load(f)), indent=2))
