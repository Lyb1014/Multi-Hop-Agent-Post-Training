# Multi-Hop Agent Post-Training

Code companion for *TextSearch-R1: Evidence Connectivity and Partial Credit for Multi-Hop Retrieval Agents*.

This repository contains code only. It excludes private training records, API credentials, test questions, trajectories, experimental result files, large indexes and model checkpoints. It supports code inspection and self-contained tests. Training and historical score reproduction require the original external artifacts.

## Quick check

Use Python 3.11 or newer in this directory. The tests use the standard library and synthetic fixtures.

    python3 -m unittest -v test_core test_grpo

The tests cover rubric reachability, mutually exclusive coverage, the attainable reward range, format checks, group standardization, action parsing and answer matching.

## Workflow

1. The source data are public [InfoSeek research trees](https://github.com/VectorSpaceLab/InfoSeek). Local question splits and trajectories are derived artifacts. The paper does not report the official InfoSeek Eval benchmark.
2. `infoseek_supervision.py` and `rl_rubrics.py` contain the tree and criterion conversion logic. The latter exposes convert_task and validate_record for already prepared metadata and audit records. Keep gold bindings outside actor prompts.
3. `python3 prepare_lf_sft_data.py --source INPUT --output OUTPUT` converts prepared train.jsonl and validation.jsonl conversations to ShareGPT records and checks the round trip. Each source record contains id, messages and tools. Train full parameters with LLaMA-Factory and the qwen3_nothink template. Mask prompt and tool outputs, retain assistant history, disable packing and use cutoff 4608. The paper specifies the optimizer settings.
4. `actor.py` runs sampled tool interaction on a CUDA worker. See its argparse interface and `tools.py` for the dense service contract. It expects local checkpoint files, JSONL records containing only id/question/system/tools, a protocol JSON and an existing search endpoint with /health and /retrieve. Supply seed, batch_size, max_context_tokens, max_new_tokens_per_turn, max_total_generated_tokens, max_search_calls, temperature and top_p. Tool returns are observations only.
5. `train.py` implements the four-rank FSDP update for an already assembled training batch. `durable.py` provides checkpoint safeguards. A run directory must contain config.json (seed, policy, learning_rate, grad_clip, loss_agg_mode) and step_N/training_batch.json with 64 trajectories including tokenized turns and per-criterion judge decisions, plus previous state after step one. Use a dedicated run directory. The worker replaces incomplete staging directories. An example launch with a prepared run is `torchrun --nproc_per_node=4 train.py --run RUN --step 1`. Use a compatible CUDA stack with torch, transformers, flash-attn, numpy, LLaMA-Factory and verl 0.6.1. Cluster orchestration, retrieval service, external judge and data assets are outside this release.

## Four-term GRPO training

Use a fresh run directory for each objective. Set `reward_rule` in config.json to `four_term` (default) or `gated` (the [CaRR](https://arxiv.org/abs/2601.06021) adaptation used in the archived baseline). The synthetic GPU toy path bypasses judging. The real worker invokes grpo_reward.prepare_update before sharding. It replaces stale rewards and advantages, groups by question, uses sample standard deviation with epsilon 1e-6, and passes the resulting advantages to the token-weighted actor. The checkpoint manifest records the rule.

Each batch is a list of eight groups of eight rows in any order. Each row contains:

- trajectory with id (group_id followed by ::rollout: and a unique index), status, answer and turns containing prompt_ids and response_ids.
- score with group_id, matching rollout_id and status, binary outcome, and rubric_details keyed by the full fixed criterion set. For answered trajectories each criterion needs Boolean supported and connected flags from the evidence judge. Feeding only the old scalar process score is insufficient.
- Optionally, rubrics containing id and entity_slots plus score.entities mapping slots to assigned names. With these supplied, the code recomputes answer connectivity by graph traversal using the support verdicts instead of relying on the connected flags.

The four-term score is 0.6 O + 0.2 C + 0.1 D + 0.1 F. Connected and disconnected evidence share a denominator, so the maximum is 0.9. Supply full judgments even for all-wrong groups. Do not filter them on the baseline reward. Policy budget failures receive zero. Infrastructure errors, missing verdicts and incomplete groups require correction before training. If a whole batch has no advantage signal, supply a fresh batch at the same step. The worker stops before launching distributed optimization in this case.

The CPU tests exercise the same reward and actor-turn builder as train.py. They do not train a new GPU checkpoint. The paper distinguishes the historical baseline and fixed-trajectory replay from separately reported project figures. No result is attributed to a new training run of this release.

## Offline analysis

With compatible private inputs:

    python3 audit.py test COMPARISON.json
    python3 audit.py validation TRAJECTORIES.jsonl
    python3 reward.py GROUP_A.json GROUP_B.json
    python3 plot.py COMPARISON.json GROUP_B.json

The test report maps models to base/sft/rl summaries with aligned question_ids, by_hop counts and aggregate rates. The validation log contains metric and trajectory objects per line. A group contains native_rl_record.rubrics, entire_group_scores.scores and entire_group_trajectories. The eight completed rollouts must match by ID. Existing judge decisions are reused. No judge API is contacted. Plotting alone requires ReportLab. The plots are written to the working directory.

The manuscript uses the [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep) Codex workflow instructions for retrospective result analysis, evidence mapping, plotting and writing. The original training predates manuscript preparation.
