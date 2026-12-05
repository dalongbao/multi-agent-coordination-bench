# MAC Bench × Qwen3.8-27B: sweep handoff

As of 2026-12-02. The sweep is stopped with 106 trials scored: all 81 of repeat 1, 21 of repeat 2 and 4 of repeat 3.
Per-trial scores are in [`results.csv`](results.csv).

- **What was run:** MAC Bench from this repo, with Qwen3.8-27B served locally on 4× RTX A6000. It covers 12 tasks and
  3 conditions (single agent, board team, no-messages team) at k = 1, 2, 4, 8.
- **Headline:** almost every trial scored 0. The model server gave each agent only about 30–60 model calls in 4
  hours, so most teams never pushed work to grade.
- **The one real result:** RNA Secondary Structure, board team, k=8, scored 0.509. It was checked and is genuine.

## Experimental setup

Every trial is one `harbor run` through the multi-agent harness on local Docker. Each agent runs Claude Code, which
calls a hub proxy, which forwards to a local vLLM server running Qwen.

| Parameter | Value |
| --- | --- |
| Model | Qwen3.8-27B, BF16, served as `qwen3.8-27b` |
| Serving | vLLM 0.34, tensor parallel 4 over 4× RTX A6000 48 GB, 256K context, `qwen3_coder` tool parser, `qwen3` reasoning parser, at `172.17.0.1:8000` (Anthropic `/v1/messages`) |
| Reasoning effort | Pinned to `xhigh` (Qwen's default and highest) in the chat template, for every request |
| Agent CLI | Claude Code (`--ak harness=claude-code`), no `--ak effort` |
| Backend | Local Docker; agents have internet access (network isolation not enforced, by choice) |
| Conditions | `single` (k=1), `board` (k=2, 4, 8: text board + shared git), `nocomm` (k=2, 4, 8: every board message refused) |
| No-messages policy | `tasks/seed-to-profit/task/environment/hub/no_messages_policy.py`, used for every task; skipped for `holdout`, whose board is already closed |
| Orchestration, hub size, plugins, grading marks | Each task's own README settings |
| Time limit | Each task's own: 14,400–15,300 s (about 4 h) |
| Budget | `budget_usd=1000000`, never binding; time ends runs |
| Repeats | 3 planned, repeat 1 first |
| Max agents running at once | 16 |
| Trials per repeat | 81 (12 tasks × 7 configs, minus 3 holdout no-messages configs) |

## Results so far

Teams edge out single agents, but 95 of 106 trials scored 0, so the gap between conditions is not meaningful.

| Condition | Scored trials | Mean score | Trials above 0 |
| --- | --- | --- | --- |
| Single agent (k=1) | 28 | 0.000 | 0 |
| Board team (k=2, 4, 8) | 41 | 0.014 | 5 |
| No-messages team (k=2, 4, 8) | 37 | 0.005 | 6 |

Every trial above 0, all from repeat 1:

| Trial | Score |
| --- | --- |
| rna-secondary-structure, board, k=8 | 0.509 |
| rna-secondary-structure, no-messages, k=2 | 0.086 |
| holdout, board, k=8 | 0.030 |
| seed-to-profit, no-messages, k=4 | 0.028 |
| spectrum-to-molecule, no-messages, k=8 | 0.027 |
| mars-return, no-messages, k=8 | 0.017 |
| rna-secondary-structure, no-messages, k=8 | 0.016 |
| seed-to-profit, board, k=2 | 0.015 |
| spectrum-to-molecule, no-messages, k=4 | 0.011 |
| rna-secondary-structure, board, k=4 | 0.006 |
| power-outage, board, k=8 | 0.000001 |

The RNA k=8 board result made 521 model calls and 2 commits on 15 files, sent 13 board messages, and returned all
1,496 predictions in grading. For comparison, the Chicago k=8 board trial made 242 calls (about 30 per agent), sent
6 messages and made 0 commits.

## Problems hit and fixes

| When | Problem | Fix |
| --- | --- | --- |
| 2026-11-28 00:18 | Claude Code's tool search puts `tool_reference` items in tool results; Qwen's template rejects them, stalling agents | Template renders them as `[tool loaded: <name>]`, and any other unknown item as JSON text instead of erroring |
| 2026-11-28 00:05 | 96 of 97 requests failed with HTTP 400: Claude Code sends effort `high` (rna/spectrum images send `max`); Qwen's template only accepts `xhigh`, `medium`, `low` | Template pins effort to `xhigh` |
| 2026-11-27 23:46 | vLLM failed at startup: FlashInfer JIT-compiles kernels with the system nvcc (CUDA 12.4), which rejects `--compress-mode` | `VLLM_USE_FLASHINFER_SAMPLER=0` |
| 2026-11-27 | The hub proxy refuses models missing from its price table | Added `qwen3.8-27b` at a nominal $0.30/M in, $2.40/M out to `harness/src/multi_agent_harness/proxy/pricing.json` |
| 2026-11-27 | Custom upstream only configures a provider whose key is set | `ANTHROPIC_API_KEY=local-vllm` in the env file (vLLM ignores it) |
| 2026-11-27 | Caverescue build needs numpy and Pillow | Installed into the harness venv |

The two attempts stopped by the template fixes are excluded from the results. The counted run began on 2026-11-28 at
00:30.

## Known limitations

- **Throughput:** with 16 agents sharing one server, generation averaged 45 tokens/s in total, about 3 tokens/s per
  agent. This is why nearly everything scored 0.
- **KV cache full:** the KV cache sat at 90–98% of 1.78M tokens. Cached conversation prefixes kept getting dropped,
  so agents' full contexts were re-read each turn.
- **Splitting the GPUs doesn't help:** two 2-GPU BF16 servers hold about 0.96M tokens of KV against about 1.6M
  needed. With FP8 weights the total KV stays about the same, and the model being evaluated changes.
- **No network isolation:** on Docker the agents had internet access, so Compressor Sprint scores could be
  contaminated by downloaded compressors.
- **Load confound:** per-agent speed depends on how many agents share the server. The driver keeps load near 16.
- **Not comparable with the paper:** the paper's reference runs used Opus 5.5 over the API at max effort.

## How to resume

The scripts expect to run from `~/mac-run/`. That folder also holds `jobs/`, the venvs and the env file
`qwen.env` (`ANTHROPIC_API_KEY=local-vllm`). The driver skips trials that already have a verifier reward.

1. Start the model server (holds all 4 GPUs) and wait about 4 minutes for `Application startup complete` in
   `vllm.log`:

```bash
cd ~/mac-run && VLLM_USE_FLASHINFER_SAMPLER=0 vllm-env/bin/vllm serve Qwen/Qwen3.8-27B \
  --served-model-name qwen3.8-27b --host 172.17.0.1 --port 8000 --tensor-parallel-size 4 \
  --max-model-len 262144 --gpu-memory-utilization 0.90 --max-num-seqs 48 --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --generation-config auto --chat-template qwen_chat_template.jinja > vllm.log 2>&1 &
```

2. Start the sweep driver:

```bash
cd ~/mac-run && nohup harness-env/bin/python sweep.py --max-agents 16 --repeats 3 >> sweep.log 2>&1 &
```

3. Check status with `~/mac-run/monitor.sh`. An agent exit code of 143 is the normal end at the time limit.
4. To stop cleanly:
    1. Kill the driver: `pkill -f sweep.py`.
    2. Interrupt the trials:
       `pkill -INT -f "^/home/ryan/mac-run/harness-env/bin/python3? /home/ryan/mac-run/harness-env/bin/harbor run"`,
       then wait about 3 minutes.
    3. Remove leftover sandboxes: `harness-env/bin/multi-agent-harness-cleanup jobs/<job>` for each interrupted job.
    4. Stop vLLM.

For a dry run of the remaining queue: `harness-env/bin/python sweep.py --repeats 3 --dry-run`.

## Open decisions

- Finish repeats 2–3 as is (about 5 more days), or change the setup first? With most scores at 0, more repeats add
  little.
- Raise per-agent throughput: more GPUs, a smaller or quantized model, or fewer agents at once (`--max-agents`).
  Any change means rerunning repeat 1 for comparable conditions.
- Run on Daytona if network isolation matters, at least for Compressor Sprint.

## Files

| Path | What it is |
| --- | --- |
| `sweep.py` | Sweep driver: per-task flags, conditions, agent cap, resume logic |
| `monitor.sh` | One-screen status |
| `qwen_chat_template.jinja` | Qwen's chat template (Apache 2.0) with the effort pin and `tool_reference` handling |
| `results.csv` | One row per scored trial |
| `~/mac-run/jobs/<task>__<cond>__k<k>__r<rep>/` | One Harbor job per trial (not in the repo): `verifier/`, `marks/`, agent logs, `team.bundle` |
