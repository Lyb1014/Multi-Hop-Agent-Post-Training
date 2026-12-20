"""True on-policy updates using verl's FSDP PPO actor; exact per-turn observations.
Each trajectory has unit weight regardless of number/length of assistant turns.
No gradient is applied to prompt/tool tokens. This is a staged adapter, not Ray trainer.
"""

import os, json, argparse, functools, hashlib, shutil, time, math, random
import numpy as np
from durable import atomic_json, publish_checkpoint
from pathlib import Path
from datetime import timedelta
import torch
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
    FullStateDictConfig,
    LocalStateDictConfig,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Qwen3Config,
    Qwen3ForCausalLM,
)
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer
from verl import DataProto
from verl.workers.actor.dp_actor import DataParallelPPOActor
from verl.workers.config import FSDPActorConfig
from verl.utils.torch_functional import logprobs_from_logits


class TurnActor(DataParallelPPOActor):
    def _forward_micro_batch(self, m, temperature, calculate_entropy=False):
        assert not calculate_entropy, "Pilot entropy coefficient must be zero"
        # Trim only padding. Original prompt/output token IDs are never reserialized.
        start = int(m["attention_mask"][0].nonzero()[0].item())
        L = m["responses"].shape[1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.actor_module(
                input_ids=m["input_ids"][:, start:],
                attention_mask=m["attention_mask"][:, start:],
                position_ids=m["position_ids"][:, start:],
                use_cache=False,
                logits_to_keep=L + 1,
            )
            logits = out.logits[:, :-1, :] / temperature
            lp = logprobs_from_logits(logits, m["responses"])
        return None, lp


def fingerprint(model):
    h = hashlib.sha256()
    samples = []
    for p in model.parameters():
        if p.numel():
            v = p.detach().flatten()[:: max(1, p.numel() // 32)].float().cpu().clone()
            h.update(v.numpy().tobytes())
            samples.append(v)
    return h.hexdigest(), samples


def optimizer_digest(opt):
    h = hashlib.sha256()
    for key, state in sorted(opt.state_dict()["state"].items()):
        h.update(str(key).encode())
        for name, v in sorted(state.items()):
            h.update(name.encode())
            if torch.is_tensor(v):
                h.update(str((tuple(v.shape), v.dtype)).encode())
                h.update(
                    v.detach()
                    .flatten()[:: max(1, v.numel() // 32)]
                    .float()
                    .cpu()
                    .numpy()
                    .tobytes()
                )
            else:
                h.update(str(v).encode())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--toy", action="store_true")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    root = Path(a.run).resolve()
    cfg = json.load(open(root / "config.json"))
    rank = int(os.environ["RANK"])
    local = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    assert world == 4
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", timeout=timedelta(minutes=30))
    torch.set_num_threads(4)
    torch.manual_seed(cfg["seed"])
    finaldir = root / ("toy_check" if a.toy else f"step_{a.step}/checkpoint")
    outdir = finaldir.with_name(finaldir.name + ".incomplete")
    if rank == 0 and not a.verify:
        assert not (finaldir / "COMPLETE.json").exists(), (
            "Refuse to overwrite committed checkpoint"
        )
        if outdir.exists():
            shutil.rmtree(outdir)
    dist.barrier()
    outdir.mkdir(parents=True, exist_ok=True)
    if a.toy:
        mc = Qwen3Config(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            max_position_embeddings=256,
            attention_dropout=0.0,
        )
        mc._attn_implementation = "flash_attention_2"
        base = Qwen3ForCausalLM(mc).float().cuda()
        tok = None
        selected = [
            {
                "trajectory": {
                    "id": str(i),
                    "turns": [
                        {
                            "prompt_ids": [1, 2 + i % 100, 3],
                            "response_ids": [4 + i % 100, 5, 6],
                        }
                    ],
                },
                "score": {"grpo_advantage": (-1.0) ** i},
            }
            for i in range(64)
        ]
        modelpath = None
    else:
        selected = json.load(open(root / f"step_{a.step}/training_batch.json"))
        assert (
            len(selected) == 64 and len({x["trajectory"]["id"] for x in selected}) == 64
        )
        modelpath = (
            cfg["policy"]
            if a.step == 1
            else str(root / f"step_{a.step - 1}/checkpoint/hf")
        )
        tok = AutoTokenizer.from_pretrained(modelpath, local_files_only=True)
        base = AutoModelForCausalLM.from_pretrained(
            modelpath,
            local_files_only=True,
            torch_dtype=torch.float32,
            device_map={"": f"cuda:{local}"},
            attn_implementation="flash_attention_2",
        )
    base.config.use_cache = False
    base.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    assert all(p.requires_grad for p in base.parameters())
    wrap = functools.partial(
        transformer_auto_wrap_policy, transformer_layer_cls={Qwen3DecoderLayer}
    )
    model = FSDP(
        base,
        auto_wrap_policy=wrap,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.bfloat16,
        ),
        device_id=local,
        sync_module_states=True,
        use_orig_params=False,
        limit_all_gathers=True,
    )
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["learning_rate"],
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        foreach=False,
    )
    if a.verify:
        assert a.toy
        with FSDP.state_dict_type(
            model, StateDictType.LOCAL_STATE_DICT, LocalStateDictConfig()
        ):
            model.load_state_dict(
                torch.load(
                    finaldir / f"model_rank{rank}.pt",
                    weights_only=False,
                    map_location=f"cuda:{local}",
                )
            )
        opt.load_state_dict(
            torch.load(
                finaldir / f"optimizer_rank{rank}.pt",
                weights_only=False,
                map_location=f"cuda:{local}",
            )
        )
        saved = json.load(open(finaldir / f"rank{rank}_audit.json"))
        assert fingerprint(model)[0] == saved["after_fingerprint"]
        assert optimizer_digest(opt) == saved["optimizer_fingerprint"]
        rng = torch.load(
            finaldir / f"rng_rank{rank}.pt", weights_only=False, map_location="cpu"
        )
        torch.set_rng_state(rng["torch"])
        torch.cuda.set_rng_state(rng["cuda"], local)
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        atomic_json(
            root / f"fresh_restore_rank{rank}.json",
            {"passed": True, "optimizer_restored": True, "rng_restored": True},
        )
        dist.barrier()
        dist.destroy_process_group()
        return
    if not a.toy and a.step > 1:
        prev = root / f"step_{a.step - 1}/checkpoint"
        with FSDP.state_dict_type(
            model, StateDictType.LOCAL_STATE_DICT, LocalStateDictConfig()
        ):
            model.load_state_dict(
                torch.load(
                    prev / f"model_rank{rank}.pt",
                    weights_only=False,
                    map_location=f"cuda:{local}",
                )
            )
        opt.load_state_dict(
            torch.load(
                prev / f"optimizer_rank{rank}.pt",
                weights_only=False,
                map_location=f"cuda:{local}",
            )
        )
        old = json.load(open(prev / f"rank{rank}_audit.json"))
        assert fingerprint(model)[0] == old["after_fingerprint"], (
            "FP32 master checkpoint mismatch"
        )
        assert optimizer_digest(opt) == old["optimizer_fingerprint"], (
            "Optimizer state mismatch"
        )
        assert all(int(s["step"].item()) == a.step - 1 for s in opt.state.values())
        rng = torch.load(
            prev / f"rng_rank{rank}.pt", weights_only=False, map_location="cpu"
        )
        torch.set_rng_state(rng["torch"])
        torch.cuda.set_rng_state(rng["cuda"], local)
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        print("RESTORED_EXACT_MASTER_AND_OPTIMIZER", rank, flush=True)
    turns = []
    for item in selected[rank::world]:
        tr = item["trajectory"]
        adv = item["score"]["grpo_advantage"]
        total = sum(len(t["response_ids"]) for t in tr["turns"])
        assert total > 0
        for t in tr["turns"]:
            assert t["prompt_ids"] and t["response_ids"]
            turns.append(
                {
                    "prompt": t["prompt_ids"],
                    "response": t["response_ids"],
                    "adv": adv,
                    "total": total,
                    "real": True,
                }
            )
    counts = [None] * world
    dist.all_gather_object(counts, len(turns))
    N = max(counts)
    # Every rank executes the same number of collectives. Dummy rows have exactly zero gradient.
    for _ in range(N - len(turns)):
        turns.append({**turns[0], "adv": 0.0, "real": False})
    P = max(len(t["prompt"]) for t in turns)
    L = max(len(t["response"]) for t in turns)
    pad = 0 if a.toy else tok.pad_token_id
    inputs = []
    masks = []
    responses = []
    rmasks = []
    advs = []
    for t in turns:
        p, r = t["prompt"], t["response"]
        l = len(r)
        ids = [pad] * (P - len(p)) + p + r + [pad] * (L - l)
        am = [0] * (P - len(p)) + [1] * (len(p) + l) + [0] * (L - l)
        inputs.append(ids)
        masks.append(am)
        responses.append(r + [pad] * (L - l))
        rmasks.append([1] * l + [0] * (L - l))
        # verl averages turns over N, then FSDP averages 4 ranks.
        # This yields (1/64) sum_trajectory (adv / total_response_tokens) sum_token logprob.
        scale = world * N * l / (64 * t["total"])
        advs.append([t["adv"] * scale] * l + [0.0] * (L - l))
    ids = torch.tensor(inputs)
    mask = torch.tensor(masks)
    position = (mask.cumsum(-1) - 1).clamp(min=0)
    tensors = dict(
        input_ids=ids,
        attention_mask=mask,
        position_ids=position,
        responses=torch.tensor(responses),
        response_mask=torch.tensor(rmasks),
        advantages=torch.tensor(advs, dtype=torch.float32),
    )
    ac = FSDPActorConfig(
        ppo_mini_batch_size=N,
        ppo_micro_batch_size_per_gpu=1,
        ppo_epochs=1,
        use_dynamic_bsz=False,
        use_torch_compile=False,
        use_remove_padding=False,
        loss_agg_mode=cfg["loss_agg_mode"],
        use_kl_loss=False,
        entropy_coeff=0.0,
        use_rollout_log_probs=True,
        grad_clip=cfg["grad_clip"],
        clip_ratio=0.2,
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
    )
    actor = TurnActor(ac, model, opt)
    data = DataProto.from_dict(
        tensors=tensors,
        meta_info={"temperature": 0.8, "micro_batch_size": 1, "use_dynamic_bsz": False},
    )
    oldlp, _ = actor.compute_log_prob(data)
    assert torch.isfinite(oldlp).all()
    data.batch["old_log_probs"] = oldlp.detach().cpu()
    # Validate train/eval math before the first optimizer update.
    model.train()
    first = data[:1].to(f"cuda:{local}")
    with torch.no_grad():
        _, check = actor._forward_micro_batch(dict(first.batch), 0.8)
    active = first.batch["response_mask"].bool()
    mismatch = float((check - first.batch["old_log_probs"]).abs()[active].max())
    assert mismatch < 0.05, ("Preupdate policy logprob mismatch", mismatch)
    before, samples = fingerprint(model)
    started = time.time()
    metrics = actor.update_policy(data)
    after, samples_after = fingerprint(model)
    delta = max((x - y).abs().max().item() for x, y in zip(samples, samples_after))
    grad = float(metrics["actor/grad_norm"][0])
    assert math.isfinite(grad) and grad > 0, (
        "Nonfinite/zero gradient; not a successful update"
    )
    assert before != after and delta > 0, "No observed FP32 parameter change"
    assert len(opt.state) > 0 and all(
        int(s["step"].item()) == (1 if a.toy else a.step) for s in opt.state.values()
    )
    # GPU-local ShardedTensor serialization avoids the torch 2.8 CPU-copy
    # requires_grad metadata mismatch. torch.save writes storage to disk;
    # this does not change training offload or disable gradients.
    # Free activation/rollout tensors before checkpoint IO.
    del data, oldlp, first, check
    torch.cuda.empty_cache()
    with FSDP.state_dict_type(
        model,
        StateDictType.LOCAL_STATE_DICT,
        LocalStateDictConfig(offload_to_cpu=False),
    ):
        torch.save(model.state_dict(), outdir / f"model_rank{rank}.pt")
    optimizer_hash = optimizer_digest(opt)
    torch.save(opt.state_dict(), outdir / f"optimizer_rank{rank}.pt")
    torch.save(
        {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(local),
            "python": random.getstate(),
            "numpy": np.random.get_state(),
        },
        outdir / f"rng_rank{rank}.pt",
    )
    # Same-process reload validates serialization; step 2 additionally tests a fresh-process restore.
    with FSDP.state_dict_type(
        model, StateDictType.LOCAL_STATE_DICT, LocalStateDictConfig()
    ):
        model.load_state_dict(
            torch.load(
                outdir / f"model_rank{rank}.pt",
                weights_only=False,
                map_location=f"cuda:{local}",
            )
        )
    opt.load_state_dict(
        torch.load(
            outdir / f"optimizer_rank{rank}.pt",
            weights_only=False,
            map_location=f"cuda:{local}",
        )
    )
    assert fingerprint(model)[0] == after
    assert optimizer_digest(opt) == optimizer_hash
    audit = {
        "optimizer_fingerprint": optimizer_hash,
        "rank": rank,
        "before_fingerprint": before,
        "after_fingerprint": after,
        "sampled_max_abs_parameter_delta": delta,
        "grad_norm": grad,
        "preupdate_max_abs_logprob_difference": mismatch,
        "restore_verified": True,
        "optimizer_step": 1 if a.toy else a.step,
        "real_turns_on_rank": counts[rank],
        "padded_turns_on_rank": N,
        "peak_gpu_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
        "update_and_save_seconds": time.time() - started,
        "metrics": metrics,
    }
    atomic_json(outdir / f"rank{rank}_audit.json", audit)
    dist.barrier()
    with FSDP.state_dict_type(
        model,
        StateDictType.FULL_STATE_DICT,
        FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
    ):
        full = model.state_dict()
    if rank == 0:
        hf = outdir / "hf"
        hf.mkdir(exist_ok=True)
        full = {
            k: v.to(torch.bfloat16) if v.is_floating_point() else v
            for k, v in full.items()
        }
        model.module.config.use_cache = True
        model.module.save_pretrained(
            hf, state_dict=full, safe_serialization=True, max_shard_size="4GB"
        )
        if tok:
            tok.save_pretrained(hf)
        if modelpath:
            for f in ["chat_template.jinja", "generation_config.json"]:
                src = Path(modelpath) / f
                if src.exists():
                    shutil.copy2(src, hf / f)
        result = {
            "step": 1 if a.toy else a.step,
            "completed": True,
            "backend": "verl.DataParallelPPOActor",
            "global_trajectory_batch": 64,
            "retained_question_groups": 8,
            "assistant_only_loss": True,
            "old_policy_temperature": 0.8,
            "training_cpu_offload": False,
            "per_rank": [
                json.load(open(outdir / f"rank{i}_audit.json")) for i in range(world)
            ],
        }
        result["world_size"] = world
        result["config_sha256"] = hashlib.sha256(
            (root / "config.json").read_bytes()
        ).hexdigest()
        atomic_json(outdir / "COMPLETE.json", result)
        publish_checkpoint(outdir, finaldir, world)
        print(
            "TRUE_POLICY_UPDATE_COMPLETE",
            json.dumps({k: v for k, v in result.items() if k != "per_rank"}),
            flush=True,
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
