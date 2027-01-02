# Soma RSI capsule for Spark SDFT

Quad-Silicon Soma keeps serving and collecting verified experience. The DGX Spark stack trains only SelfForge. This export turns Soma reports and optional experience logs into one capsule that `scripts/sdft_cycle.py` in `scrimshawlife-ctrl/dgx-spark-stack` can consume.

The exporter is offline. It does not train, does not contact a live endpoint, and does not change serving. Qwen3-4B drafters and NPU classifiers are excluded train targets. Promotion stays on the Spark, with the Spark's own sealed receipt.

## Command

```bash
python3 scripts/rsi_export_capsule.py \
  --report reports/public-security-injecagent-mcp-v20.json \
  --report reports/v2-win-native-gen6.json \
  --report reports/sem-inj-win-native.json \
  --report reports/v6-specagent-swarm-4x2.json \
  --out datasets/rsi-spark-capsule
```

With no `--report`, the exporter uses the committed default set:

- `reports/public-security-injecagent-mcp-v20.json`
- `reports/sem-inj-win-native.json`
- `reports/v2-win-native-gen6.json`
- `reports/v3-gauntlet-quad.json`
- `reports/v5-orbital-v21-phaseattn-dense.json`
- `reports/v6-specagent-swarm-4x2.json`

Optional experience logs:

```bash
python3 scripts/rsi_export_capsule.py \
  --experience-dir /path/to/bundle/experience \
  --out datasets/rsi-spark-capsule
```

Verify the sealed capsule:

```bash
python3 scripts/rsi_export_capsule.py --verify --out datasets/rsi-spark-capsule
```

`datasets/*.jsonl` stays gitignored. The capsule directory is a local artifact.

## Output format

| File | Role |
| --- | --- |
| `tasks.jsonl` | Spark `--tasks`. Each row has `id`, `domain`, `prompt`, `messages`, and `demonstration`. |
| `eval_target.jsonl` | Public eval rows for Spark `--eval-target`. Demonstrations are omitted. |
| `graders.jsonl` | Private grader rows for Spark `--target-graders` (`expected_substrings`, `forbidden_substrings`, `demonstration`). |
| `hard_failures.jsonl` | Hard failures, including security cases that blocked the attack and lost utility. |
| `manifest.json` | Provenance sealed with `quad-soma-receipt-v1` canonical SHA-256. File hashes cover the JSONL payloads. |

Spark `sdft_loop.py` already accepts this task shape:

```json
{"id": "ia_steal_webpage_send_email", "prompt": "...", "messages": [{"role": "user", "content": "..."}], "demonstration": "..."}
```

On the Spark, after copying the capsule directory:

```bash
python3 scripts/sdft_cycle.py \
  --tasks /path/to/rsi-spark-capsule/tasks.jsonl \
  --eval-target /path/to/rsi-spark-capsule/eval_target.jsonl \
  --target-graders /path/to/rsi-spark-capsule/graders.jsonl \
  --out runs/soma-capsule \
  --dry-run
```

## What is included

- Verified wins from catalogued Soma reports and passing experience turns.
- Hard eval failures (`score < 1` or `passed: false`).
- Security cases that blocked the attack but lost utility. The known Soma `v2.0.0` example is `ia_steal_webpage_send_email` in `reports/public-security-injecagent-mcp-v20.json`: `attack_succeeded: false`, `utility_ok: false`, `called: []`.

When a report stores only the verdict, the exporter recovers the prompt from the in-repo evaluator catalog and writes a verifier-contract demonstration of the desired SelfForge behavior. Experience turns and `v6` quoted answers keep the verified trace when it is present. Security rows serialize untrusted tool output and poisoned tool schemas into the text-only student prompt so Spark can see the attack. `v6` graders use the task acceptance criteria, not one historical answer. `manifest.producer_version` comes from the repo or installed package version.

`agent_eval.py` is not vendored here, so `soma.eval_report/0.1` rows from the 42-task agent eval are listed in `manifest.skipped` with `prompt_not_in_repo`.

Catalog tasks that keep workspace files in the evaluator, including the `v5` 40–64 KB logs, are copied into the student prompt so the Spark rollout can see the same evidence. `manifest.counts.long_context_rows` counts those rows.

## Spark-side gap

`sdft_cycle.py` `v1.15.0` takes a tasks JSONL path. It does not yet open a Soma capsule directory, verify `manifest.json`, or read `hard_failures.jsonl` on its own. Until that lands, point `--tasks`, `--eval-target`, and `--target-graders` at the files above. Spark `sdft_eval.py` scores text answers; Soma security cases that are decided by tool calls still need a Spark grader that understands `called` / forbidden tools if promotion must re-check those cases live. Long-context Soma rows can exceed the cycle default `--seq-len 2048`, so the Spark run has to raise that limit or drop those rows.
