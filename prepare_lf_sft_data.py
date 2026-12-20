"""Lossless source-to-ShareGPT conversion. Does not call an LLM or retrieval."""

import argparse, collections, hashlib, json
from pathlib import Path


def dump(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def convert(x):
    msgs = x["messages"]
    assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
    out = {"id": x["id"], "system": msgs[0]["content"], "conversations": []}
    defs = [t["function"] if t.get("type") == "function" else t for t in x["tools"]]
    assert len({t["name"] for t in defs}) == len(defs)
    out["tools"] = dump(defs)
    names = {t["name"] for t in defs}
    pending = None
    call_ids = set()
    n = 0
    for i, m in enumerate(msgs[1:]):
        role = m["role"]
        if role == "user":
            assert i == 0 and pending is None
            new = {"from": "human", "value": m["content"]}
        elif role == "assistant" and m.get("tool_calls"):
            assert pending is None and not m.get("content")
            assert len(m["tool_calls"]) == 1, "Only serial tool calls supported"
            call = m["tool_calls"][0]
            assert call["id"] not in call_ids
            call_ids.add(call["id"])
            pending = (call["id"], call["function"]["name"])
            fn = dict(call["function"])
            if isinstance(fn["arguments"], str):
                fn["arguments"] = json.loads(fn["arguments"])
            assert fn["name"] in names and isinstance(fn["arguments"], dict)
            assert fn["name"] == "search"
            a = fn["arguments"]
            assert isinstance(a["queries"], list) and 1 <= len(a["queries"]) <= 3
            assert all(isinstance(z, str) and z.strip() for z in a["queries"])
            assert 1 <= a.get("top_k", 3) <= 5 and not (set(a) - {"queries", "top_k"})
            new = {"from": "function_call", "value": dump(fn)}
            n += 1
        elif role == "tool":
            assert pending == (m["tool_call_id"], m["name"])
            json.loads(m["content"])
            new = {"from": "observation", "value": m["content"]}
            pending = None
        else:
            assert (
                role == "assistant"
                and pending is None
                and i == len(msgs) - 2
                and m["content"].strip()
            )
            new = {"from": "gpt", "value": m["content"]}
        out["conversations"].append(new)
    assert pending is None and n >= 2
    assert [m["from"] for m in out["conversations"]] == ["human"] + [
        "function_call",
        "observation",
    ] * n + ["gpt"]
    return out, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    report = {"source": str(a.source), "lossless": True, "llm_calls": 0, "splits": {}}
    manifest = {}
    allids = set()
    qs = {}
    for split in ["train", "validation"]:
        src = a.source / (split + ".jsonl")
        dst = a.output / (split + "_sharegpt.jsonl")
        before = sha(src)
        count = steps = 0
        questions = set()
        hist = collections.Counter()
        with src.open() as fi, dst.with_suffix(".tmp").open("w") as fo:
            for line in fi:
                x = json.loads(line)
                assert x["id"] not in allids
                allids.add(x["id"])
                y, n = convert(x)
                # Independent semantic round-trip of all action payloads and observations.
                assert y["system"] == x["messages"][0]["content"]
                for old, new in zip(x["messages"][1:], y["conversations"]):
                    if new["from"] == "function_call":
                        fn = old["tool_calls"][0]["function"]
                        args = fn["arguments"]
                        assert json.loads(new["value"]) == {
                            "name": fn["name"],
                            "arguments": json.loads(args)
                            if isinstance(args, str)
                            else args,
                        }
                    else:
                        assert old["content"] == new["value"]
                assert json.loads(y["tools"]) == [
                    t.get("function", t) for t in x["tools"]
                ]
                fo.write(dump(y) + "\n")
                count += 1
                steps += n
                hist[n] += 1
                questions.add(x["messages"][1]["content"])
        dst.with_suffix(".tmp").replace(dst)
        assert sha(src) == before
        qs[split] = questions
        report["splits"][split] = {
            "count": count,
            "tool_calls": steps,
            "hops": dict(hist),
            "source_sha256": before,
            "output_sha256": sha(dst),
        }
        manifest["infoseek_serial_" + split] = {
            "file_name": dst.name,
            "formatting": "sharegpt",
            "columns": {
                "messages": "conversations",
                "system": "system",
                "tools": "tools",
            },
            "tags": {
                "role_tag": "from",
                "content_tag": "value",
                "user_tag": "human",
                "assistant_tag": "gpt",
                "function_tag": "function_call",
                "observation_tag": "observation",
                "system_tag": "system",
            },
        }
    assert not qs["train"] & qs["validation"]
    report["question_overlap"] = 0
    (a.output / "dataset_info.json").write_text(json.dumps(manifest, indent=2))
    (a.output / "conversion_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
