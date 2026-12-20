"""Read either the aligned test report or held-out validation trajectories."""

import json
import argparse
from collections import Counter
from statistics import mean
from metrics import answer_scores


def report(data):
    models = data["models"]
    ids = models["base"]["question_ids"]
    if len(ids) != 500 or len(set(ids)) != 500:
        raise ValueError("Expected 500 distinct IDs")
    for name in ("base", "sft", "rl"):
        m = models[name]
        if m["question_ids"] != ids or m["questions"] != 500:
            raise ValueError("Mismatched test questions")
        parts = m["by_hop"]
        if (
            sum(p["correct"] for p in parts.values()) != m["correct"]
            or sum(p["questions"] for p in parts.values()) != 500
        ):
            raise ValueError("Totals disagree")
        if any(
            p["questions"] != models["base"]["by_hop"][k]["questions"]
            for k, p in parts.items()
        ):
            raise ValueError("Different strata")
        assert abs(m["correct"] / 500 - m["em"]) < 1e-8
        print(
            name,
            m["correct"],
            m["em"],
            m["completion_rate"],
            m["citation_valid_rate"],
            m["evidence_format_rate"],
            m["mean_search_calls"],
        )
        print(
            "by hop",
            {
                k: round(p["correct"] / p["questions"] * 100, 2)
                for k, p in parts.items()
            },
        )


def diagnostics(rows):
    found = set()
    counts = Counter()
    for row in rows:
        m, t = row["metric"], row["trajectory"]
        if m["task_id"] in found:
            raise ValueError("Duplicate ID")
        found.add(m["task_id"])
        if answer_scores(m["answer"], m["gold"])["exact_match"] != m["em"]:
            raise ValueError("EM mismatch")
        qs = [
            q.strip().casefold()
            for turn in t["turns"]
            if turn.get("function")
            for q in turn["function"]["arguments"]["queries"]
        ]
        counts[(len(qs) != len(set(qs)), m["status"], m["em"])] += 1
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("test", "validation"))
    parser.add_argument("file")
    a = parser.parse_args()
    with open(a.file) as f:
        if a.kind == "test":
            report(json.load(f))
        else:
            for key, n in sorted(diagnostics(map(json.loads, f)).items()):
                print("repeat, status, EM:", key, n)
