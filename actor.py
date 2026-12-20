"""Generate actual tool trajectories using only question/system/tools; no gold labels."""

import argparse, json, hashlib, time, os, urllib.request
from pathlib import Path
from durable import atomic_json, atomic_text
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from llamafactory.hparams import DataArguments
from llamafactory.data.template import get_template_and_fix_tokenizer
from metrics import parse_action
from tools import search


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cfg = json.loads(a.protocol.read_text())
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(4)
    questions = [json.loads(l) for l in a.questions.open()]
    assert len({q["id"] for q in questions}) == len(questions)
    assert all(set(q) == {"id", "question", "system", "tools"} for q in questions), (
        "Actor inputs may not contain private labels."
    )
    if a.limit:
        questions = questions[: a.limit]
    with urllib.request.urlopen(a.endpoint + "/health", timeout=30) as resp:
        env = json.load(resp)
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    tpl = get_template_and_fix_tokenizer(tok, DataArguments(template="qwen3_nothink"))
    stops = tpl.get_stop_token_ids(tok)
    model = AutoModelForCausalLM.from_pretrained(
        a.model,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map={"": "cuda:0"},
    ).eval()
    model.config.use_cache = True
    tok.padding_side = "left"
    a.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model": a.model,
        "question_sha256": hashlib.sha256(a.questions.read_bytes()).hexdigest(),
        "protocol_sha256": hashlib.sha256(a.protocol.read_bytes()).hexdigest(),
        "environment_id": env["environment_id"],
        "limit": a.limit,
    }
    mp = a.output / "actor_manifest.json"
    if mp.exists():
        assert json.loads(mp.read_text()) == manifest
    else:
        atomic_json(mp, manifest)
    output = a.output / "predictions.jsonl"
    done = {}
    records = a.output / "records"
    records.mkdir(exist_ok=True)
    for p in records.glob("*.json"):
        r = json.load(open(p))
        if r["status"] == "environment_error":
            atomic_json(
                a.output
                / "environment_failures"
                / (p.stem + "_" + str(time.time_ns()) + ".json"),
                r,
            )
            continue
        done[r["id"]] = r
    assert set(done) <= {q["id"] for q in questions}

    def export():
        atomic_text(
            output,
            "".join(
                json.dumps(done[q["id"]], ensure_ascii=False) + "\n"
                for q in questions
                if q["id"] in done
            ),
        )

    export()
    todo = [q for q in questions if q["id"] not in done]

    def finish(s, status, answer=""):
        s["status"] = status
        s["answer"] = answer
        s["elapsed_seconds"] = time.monotonic() - s.pop("_start")
        s.pop("_question")
        s.pop("_messages")
        atomic_json(
            records / (hashlib.sha256(s["id"].encode()).hexdigest() + ".json"), s
        )
        done[s["id"]] = s
        export()
        print(
            json.dumps(
                {
                    "id": s["id"],
                    "status": status,
                    "search_calls": s["search_calls"],
                    "generated_tokens": s["generated_tokens"],
                }
            ),
            flush=True,
        )

    for offset in range(0, len(todo), cfg["batch_size"]):
        states = [
            {
                "id": q["id"],
                "_question": q,
                "_messages": [{"role": "user", "content": q["question"]}],
                "_start": time.monotonic(),
                "status": "running",
                "turns": [],
                "search_calls": 0,
                "query_count": 0,
                "action_attempts": 0,
                "valid_tool_calls": 0,
                "generated_tokens": 0,
            }
            for q in todo[offset : offset + cfg["batch_size"]]
        ]
        while any(s["status"] == "running" for s in states):
            active = []
            enc = []
            for s in states:
                if s["status"] != "running":
                    continue
                q = s["_question"]
                defs = [t.get("function", t) for t in q["tools"]]
                ids, _ = tpl.encode_oneturn(
                    tok,
                    s["_messages"] + [{"role": "assistant", "content": ""}],
                    q["system"]
                    + ("\n" + cfg["system_suffix"] if cfg.get("system_suffix") else ""),
                    json.dumps(defs, ensure_ascii=False, separators=(",", ":")),
                )
                ids += tok.encode(
                    cfg.get("inference_assistant_prefix", ""), add_special_tokens=False
                )
                if (
                    len(ids) + cfg["max_new_tokens_per_turn"]
                    > cfg["max_context_tokens"]
                ):
                    finish(s, "context_budget")
                    continue
                if (
                    s["generated_tokens"] + cfg["max_new_tokens_per_turn"]
                    > cfg["max_total_generated_tokens"]
                ):
                    finish(s, "generation_budget")
                    continue
                active.append(s)
                enc.append(ids)
            if not active:
                break
            batch = tok.pad({"input_ids": enc}, padding=True, return_tensors="pt").to(
                "cuda:0"
            )
            with torch.inference_mode():
                out = model.generate(
                    **batch,
                    max_new_tokens=cfg["max_new_tokens_per_turn"],
                    do_sample=True,
                    temperature=cfg["temperature"],
                    top_p=cfg["top_p"],
                    top_k=0,
                    eos_token_id=stops,
                    pad_token_id=tok.pad_token_id,
                    use_cache=True,
                )
            width = batch["input_ids"].shape[1]
            for s, seq in zip(active, out[:, width:].tolist()):
                end = next((i for i, t in enumerate(seq) if t in stops), len(seq))
                generated = seq[:end]
                raw = tok.decode(generated, skip_special_tokens=False)
                s["generated_tokens"] += len(generated) + (end < len(seq))
                turn = {
                    "raw_output": raw,
                    "generated_tokens": len(generated),
                    "input_tokens": len(enc[active.index(s)]),
                    "prompt_ids": enc[active.index(s)],
                    "response_ids": seq[: end + 1] if end < len(seq) else seq,
                }
                s["turns"].append(turn)
                if end == len(seq):
                    finish(s, "turn_token_budget")
                    continue
                try:
                    kind, payload = parse_action(raw)
                except (ValueError, TypeError, KeyError) as e:
                    s["action_attempts"] += 1
                    turn["error"] = str(e)
                    finish(s, "format_error")
                    continue
                if kind == "answer":
                    finish(s, "answered", payload)
                    continue
                s["action_attempts"] += 1
                s["valid_tool_calls"] += 1
                if s["search_calls"] >= cfg["max_search_calls"]:
                    finish(s, "search_budget")
                    continue
                s["search_calls"] += 1
                s["query_count"] += len(payload["arguments"]["queries"])
                turn["function"] = payload
                success = False
                for attempt in range(3):
                    try:
                        obs = search(
                            payload["arguments"], a.endpoint, env["environment_id"]
                        )
                        success = True
                        break
                    except Exception as e:
                        turn["infrastructure_error"] = type(e).__name__
                if not success:
                    finish(s, "environment_error")
                    continue
                turn["observation"] = obs
                s["_messages"].extend(
                    [
                        {
                            "role": "function",
                            "content": json.dumps(
                                payload, ensure_ascii=False, separators=(",", ":")
                            ),
                        },
                        {
                            "role": "observation",
                            "content": json.dumps(
                                obs, ensure_ascii=False, separators=(",", ":")
                            ),
                        },
                    ]
                )
    print("ACTOR_COMPLETE", len(questions), flush=True)


if __name__ == "__main__":
    main()
