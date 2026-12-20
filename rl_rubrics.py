"""Deterministic native RL rubric export from official InfoSeek trees.
No model, retrieval, SFT transcript parser, or verl dependency.
"""

import argparse
import collections
import hashlib
import itertools
import json
import re
import unicodedata
from pathlib import Path
from urllib.parse import unquote

from infoseek_supervision import compile_tree

VERSION = "infoseek_tree_rubrics_v1"
SPLITS = {
    "train": ("rl_train", 3000),
    "validation": ("rl_validation", 500),
    "test": ("test", 500),
}


def dump(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True)


def digest(x):
    return hashlib.sha256(dump(x).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def read_rows(path):
    with open(path) as f:
        for i, line in enumerate(f):
            if line.strip():
                yield i, json.loads(line)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def norm(text):
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    return " ".join("".join(c if c.isalnum() else " " for c in text).split())


def name_variants(node):
    # No fuzzy name matching or surname-only inference.
    out = [node["entity"], unquote(node.get("href") or "").replace("_", " ")]
    out += [re.sub(r"\s*\([^)]*\)\s*$", "", s).strip() for s in list(out)]
    return sorted(
        {s for s in out if s and len(norm(s)) >= 4}, key=lambda s: (-len(s), s)
    )


def public_binding(node, question):
    nq = " " + norm(question) + " "
    for name in name_variants(node):
        if " " + norm(name) + " " in nq:
            return name
    return None


def renderer(nodes, public, slots):
    """Single-pass replacement: inserted strings can never be reinterpreted as IDs."""
    name_owner = collections.defaultdict(set)
    for nid, node in nodes.items():
        if node["kind"] == "entity":
            for name in name_variants(node):
                name_owner[name.casefold()].add(nid)
    literal_names = {
        name: next(iter(owners))
        for name, owners in name_owner.items()
        if len(owners) == 1
    }
    # Match literal names before bare tree IDs, including names containing capital initials.
    name_pattern = "|".join(
        re.escape(s) for s in sorted(literal_names, key=len, reverse=True)
    )
    id_pattern = "|".join(re.escape(s) for s in sorted(nodes, key=len, reverse=True))
    pattern = re.compile(
        (r"(?<!\w)(?P<name>(?i:" + name_pattern + r"))(?!\w)|" if name_pattern else "")
        + r"(?<!\w)(?P<node>"
        + id_pattern
        + r")(?!\w)"
    )

    def render(claim):
        refs, unresolved = set(), set()

        def replace(m):
            if m.groupdict().get("name") is not None:
                nid = literal_names[m.group("name").casefold()]
                if nid in public:
                    refs.add(nid)
                # Literal source names are not node references. Preserve verbatim:
                # e.g. "Blaston and District Agricultural Society" is an organization,
                # not "<E0> and District Agricultural Society".
                return m.group()
            nid = m.group("node")
            node = nodes[nid]
            if node["kind"] != "entity":
                unresolved.add(nid)
                return m.group()
            refs.add(nid)
            return public[nid] if nid in public else "<" + slots[nid] + ">"

        text = pattern.sub(replace, claim)
        return text, refs, unresolved

    return render


def reachable_indices(rubrics, start="E0"):
    seen, found = {start}, set()
    changed = True
    while changed:
        changed = False
        for i, rubric in enumerate(rubrics):
            if i not in found and seen.intersection(rubric["entity_slots"]):
                found.add(i)
                seen.update(rubric["entity_slots"])
                changed = True
    return found


def convert_task(item, metadata, audit, raw, raw_location):
    original, _ = compile_tree(raw, item["source"]["source_line"])
    plan = audit["plan"]
    require(audit["id"] == item["id"], "audit_id_mismatch")
    require(
        original["question"] == item["question"] == plan["question"],
        "question_mismatch",
    )
    require(original["answer"] == item["answer"] == plan["answer"], "answer_mismatch")
    require(
        original["question_sha256"] == item["source"]["question_sha256"],
        "source_question_hash_mismatch",
    )
    require(plan["path_id"] == item["source"]["path_id"], "path_id_mismatch")
    nodes = {n["id"]: n for n in original["nodes"]}
    path_ids = plan["path_node_ids_root_to_leaf"]
    require(len(path_ids) - 1 == item["hops"], "hop_count_mismatch")
    require(path_ids[0] == original["root_id"], "path_root_mismatch")
    require(len(path_ids) == len(set(path_ids)), "repeated_path_node")
    for prev, nid in zip(path_ids, path_ids[1:]):
        require(
            nodes[nid]["kind"] == "entity" and nodes[nid]["parent"] == prev,
            "source_path_structure_mismatch",
        )

    public = {}
    for nid, n in nodes.items():
        if n["kind"] == "entity" and nid != original["root_id"]:
            binding = public_binding(n, item["question"])
            if binding:
                public[nid] = binding
    entity_order = [original["root_id"]] + [
        n["id"]
        for n in original["nodes"]
        if n["kind"] == "entity" and n["id"] != original["root_id"]
    ]
    slots = {
        nid: "E" + str(i)
        for i, nid in enumerate(nid for nid in entity_order if nid not in public)
    }
    require(slots[original["root_id"]] == "E0", "answer_slot_mismatch")
    render = renderer(nodes, public, slots)
    rubrics, contexts, blocked = [], [], []
    seen = {}
    for index, edge in enumerate(original["edges"]):
        statement, refs, unresolved = render(edge["claim"])
        provenance = {
            "edge_index": index,
            "source_node_id": edge["source"],
            "target_node_id": edge["target"],
            "original_claim": edge["claim"],
        }
        base = {
            "statement": statement,
            "source_claims": [provenance],
            "referenced_source_node_ids": sorted(refs),
        }
        if unresolved:
            blocked.append(
                {
                    **base,
                    "reason": "attribute_node_used_as_entity",
                    "unresolved_node_ids": sorted(unresolved),
                }
            )
            continue

        target = nodes.get(edge["target"])
        binding_method = "explicit_claim_references"
        # Attribute leaves belong to their explicit source container in the original tree.
        # Preserve that context without rewriting pronouns or guessing the grammatical subject.
        if target and target["kind"] == "attribute" and edge["source"] not in refs:
            owner = nodes[edge["source"]]
            if owner["kind"] != "entity":
                blocked.append({**base, "reason": "attribute_without_entity_owner"})
                continue
            owner_text = public.get(
                edge["source"], "<" + slots.get(edge["source"], "") + ">"
            )
            statement = "In the context of " + owner_text + ": " + statement
            refs.add(edge["source"])
            binding_method = "explicit_source_attribute_context"
        hidden = sorted(
            {slots[nid] for nid in refs if nid in slots}, key=lambda s: int(s[1:])
        )
        known = sorted(nid for nid in refs if nid in public)
        kind = (
            "local_condition"
            if target is None or target["kind"] == "attribute"
            else "entity_relation"
        )
        converted = {
            "statement": statement,
            "entity_slots": hidden,
            "known_entity_node_ids": known,
            "kind": kind,
            "binding_method": binding_method,
            "source_claims": [provenance],
            "referenced_source_node_ids": sorted(refs),
        }
        if not hidden:
            contexts.append(
                {
                    **converted,
                    "reason": "known_entities_only",
                    "included_in_process_denominator": False,
                }
            )
            continue
        key = (statement.strip().rstrip("."), tuple(hidden))
        if key in seen:
            rubrics[seen[key]]["source_claims"].append(provenance)
        else:
            seen[key] = len(rubrics)
            rubrics.append({"id": "r" + str(len(rubrics) + 1), **converted})

    require(bool(rubrics), "no_scoring_rubrics")
    reachable = reachable_indices(rubrics)
    disconnected = [r["id"] for i, r in enumerate(rubrics) if i not in reachable]
    # Fixed literal anchors cannot bridge hidden-entity components in original CaRR.
    # Preserve such constraints and flag them; do not silently change the reward graph.
    issues = []
    if blocked:
        issues.append("unresolved_source_claims")
    if disconnected:
        issues.append("hidden_entity_graph_disconnected")
    record = {
        "id": item["id"],
        "split": item["split"],
        "question": item["question"],
        "answer": item["answer"],
        "hops": item["hops"],
        "rubric_version": VERSION,
        "entity_slots": [
            {"id": slot, "role": "answer" if slot == "E0" else "intermediate"}
            for nid, slot in slots.items()
        ],
        "known_entities": [
            {"source_node_id": nid, "name_in_question": public[nid]}
            for nid in entity_order
            if nid in public
        ],
        "rubrics": rubrics,
        "public_context_constraints": contexts,
        "unresolved_constraints": blocked,
        "question_context": item["question"],
        "source": item["source"],
        "checks": {
            "question_answer_preserved": True,
            "answer_name_mentioned_in_question": bool(
                public_binding(nodes[original["root_id"]], item["question"])
            ),
            "selected_path_verified": True,
            "all_source_claims_accounted_for": True,
            "source_claim_count": len(original["edges"]),
            "rubric_count": len(rubrics),
            "public_context_count": len(contexts),
            "unresolved_count": len(blocked),
            "disconnected_rubric_ids": disconnected,
            "context_bound_attribute_count": sum(
                r["binding_method"] == "explicit_source_attribute_context"
                for r in rubrics
            ),
            "complete_question_semantic_coverage_verified": False,
            "semantic_uniqueness_proven": False,
            "source_fact_entailment_rechecked": False,
        },
        "rubrics_ready": not issues,
        "status": "converted_program_validated"
        if not issues
        else "converted_needs_reference_review",
        "review_reasons": issues,
        "provenance_policy": "official_final_tree_claims; no model extraction; no SFT observations",
        "coverage_policy": "All original tree claims retained. Question-only implicit constraints "
        "remain in question_context, not invented as atomic rubrics.",
    }
    private = {
        "id": item["id"],
        "source": item["source"],
        "raw_tree_location": raw_location,
        "raw_root_sha256": digest(raw["root"]),
        "original_tree": raw["root"],
        "source_plan_sha256": digest(original),
        "selected_path_node_ids_root_to_leaf": path_ids,
        "off_path_public_bindings": plan.get("off_path_public_bindings", {}),
        "private_gold_entities": {
            slot: {
                "source_node_id": nid,
                "entity": nodes[nid]["entity"],
                "href": nodes[nid].get("href"),
            }
            for nid, slot in slots.items()
        },
        "all_source_nodes": original["nodes"],
        "all_source_edges": original["edges"],
        "source_corpus_sha256": metadata.get("corpus_sha256"),
        "historical_observation_environment": metadata.get("environment_id"),
        "historical_documents_for_audit_only": [
            {"step": s["step"], "documents": s.get("documents", [])}
            for s in audit.get("steps", [])
        ],
        "historical_documents_must_not_be_used_as_rollout_evidence": True,
    }
    validate_record(record, private)
    return record, private


def validate_record(record, private):
    require(
        record["question"] == private["original_tree"]["question"], "changed_question"
    )
    require(record["answer"] == private["original_tree"]["entity"], "changed_answer")
    slots = {s["id"] for s in record["entity_slots"]}
    require("E0" in slots, "missing_E0")
    require(slots == set(private["private_gold_entities"]), "slot_map_mismatch")
    claims = []
    for group in ["rubrics", "public_context_constraints", "unresolved_constraints"]:
        for r in record[group]:
            claims += [p["edge_index"] for p in r["source_claims"]]
            for p in r["source_claims"]:
                e = private["all_source_edges"][p["edge_index"]]
                require(p["original_claim"] == e["claim"], "changed_source_claim")
            if group == "rubrics":
                actual = set(re.findall(r"<(E\d+)>", r["statement"]))
                require(
                    actual == set(r["entity_slots"]) and actual <= slots,
                    "slot_statement_mismatch",
                )
                require(bool(actual), "empty_scoring_slots")
    require(
        sorted(claims) == list(range(len(private["all_source_edges"]))),
        "source_claim_missing_or_duplicated",
    )
    require(
        len(record["rubrics"]) == len({r["id"] for r in record["rubrics"]}),
        "duplicate_rubric_ids",
    )
