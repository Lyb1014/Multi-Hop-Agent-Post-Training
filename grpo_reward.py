"""Build question-relative GRPO advantages before distributed sharding."""
from collections import defaultdict
from reward import advantages, coverage, proposed, well_formed

STOPS = {"context_budget", "turn_token_budget", "generation_budget",
         "format_error", "search_budget"}


def components(item):
    t, s = item["trajectory"], item["score"]
    if t["id"] != s["rollout_id"] or t["status"] != s["status"]:
        raise ValueError("Verdict does not match trajectory")
    if t["status"] in STOPS:
        return 0, 0., 0., 0
    if t["status"] != "answered":
        raise ValueError("Retry failed judgments or environment errors upstream")
    details = s["rubric_details"]
    if not details or any(type(v["supported"]) is not bool for v in details.values()):
        raise ValueError("Need a Boolean support verdict for every criterion")
    if "rubrics" in item:
        rubrics = item["rubrics"]
        if {r["id"] for r in rubrics} != set(details):
            raise ValueError("Incomplete rubric set")
        c, d = coverage(rubrics, s["entities"],
                        {k: v["supported"] for k,v in details.items()})
    else:
        # The legacy judge exports one row per criterion including unsupported ones.
        for v in details.values():
            if type(v["connected"]) is not bool or (v["connected"] and not v["supported"]):
                raise ValueError("Invalid reachability flag")
        c = sum(v["connected"] for v in details.values()) / len(details)
        d = sum(v["supported"] and not v["connected"] for v in details.values()) / len(details)
    o = s["outcome"]
    if o not in (0,1):
        raise ValueError("Outcome must be binary")
    return o, c, d, well_formed(t["answer"].rsplit("## References",1)[0].strip())


def score_batch(batch, rule="four_term", expected_groups=8):
    if rule not in {"four_term", "gated"}:
        raise ValueError("Unknown reward rule")
    groups = defaultdict(list)
    seen = set()
    parts = []
    for i,item in enumerate(batch):
        s = item["score"]
        gid, rid = s["group_id"], s["rollout_id"]
        if not gid or rid in seen or not rid.startswith(gid + "::rollout:"):
            raise ValueError("Bad question assignment or duplicate rollout")
        seen.add(rid)
        groups[gid].append(i)
        parts.append(components(item))
    if len(groups) != expected_groups or any(len(g)!=8 for g in groups.values()):
        raise ValueError("Expected complete groups of eight")
    out = [None] * len(batch)
    for group in groups.values():
        sets = [set(batch[i]["score"]["rubric_details"]) for i in group
                if batch[i]["trajectory"]["status"]=="answered"]
        if sets and any(keys!=sets[0] for keys in sets):
            raise ValueError("Criterion IDs must be fixed within a question")
        top = max(parts[i][1] for i in group)
        values = []
        for i in group:
            o,c,d,f = parts[i]
            if rule == "four_term":
                values.append(proposed(o,c,d,f))
            else:
                values.append(o * (.7 + .3*(c/top if top else 0)))
        for i,r,a in zip(group,values,advantages(values)):
            score = {**batch[i]["score"], "reward_rule":rule,
                     "components":dict(zip("OCDF",parts[i])),
                     "reward":r, "grpo_advantage":a}
            out[i] = {**batch[i], "score":score}
    return out


def prepare_update(batch, rule):
    selected = score_batch(batch, rule)
    if not any(abs(x["score"]["grpo_advantage"])>1e-8 for x in selected):
        raise ValueError("No signal in this batch. Supply a new batch without advancing the optimizer.")
    return selected


def actor_turns(selected, rank, world):
    """Expand only after global grouping. Token weighting is applied in train.py."""
    turns = []
    for item in selected[rank::world]:
        tr = item["trajectory"]
        adv = item["score"]["grpo_advantage"]
        total = sum(len(t["response_ids"]) for t in tr["turns"])
        if not total:
            raise ValueError("No generated tokens")
        for t in tr["turns"]:
            if not t["prompt_ids"] or not t["response_ids"]:
                raise ValueError("Expected aligned prompt and sampled response tokens")
            turns.append(dict(prompt=t["prompt_ids"],response=t["response_ids"],
                              adv=adv,total=total,real=True))
    return turns

