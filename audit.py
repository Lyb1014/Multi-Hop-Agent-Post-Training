"""Read either the aligned test report or held-out validation trajectories."""

import json
import argparse
from collections import Counter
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
    by_repeat = Counter()
    by_length = Counter()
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
        n = m["search_calls"]
        if n != len(qs):
            raise ValueError("Expected one query per call")
        duplicates = n - len(set(qs))
        repeat = bool(duplicates)
        counts[(repeat, m["status"], m["em"])] += 1
        by_repeat[repeat] += n
        band = (n - 2) // 3
        if not 2 <= n <= 10:
            raise ValueError("Call count outside the validation panel range")
        for key, value in dict(questions=1, calls=n, duplicates=duplicates,
                               correct=m["em"], context=m["status"] == "context_budget").items():
            by_length[band, key] += value
    print("Calls grouped by repeated query", dict(by_repeat))
    for i, label in enumerate(("2-4", "5-7", "8-10")):
        print(label, {key: value for (band, key), value in by_length.items() if i == band})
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
