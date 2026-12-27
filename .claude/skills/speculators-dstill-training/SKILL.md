---
name: speculators-dstill-training
description: Adapt, configure and launch two-stage DStill training for a DFlash drafter in Speculators. Use for verifier-specific training recipes, on-policy dataset preparation, GPU allocation and teacher-to-student launches. Uses Inkling 2 Mini as the worked example.
---

# Train a DStill drafter

Use the selected Speculators checkout. Read [Inkling 2 Mini](references/inkling-2-mini.md) for the worked example, including the OpenPerfectBlend commands. For a different verifier, use its own metadata and any existing matching recipe. Run commands from the repository root.

Distinguish a request for a plan or command from a request to launch. Reuse the user's existing snapshots, prepared data, environment and assigned GPUs. Ask only for missing decisions that change the run, such as where compute is available.

## 1. Choose the verifier and draft

Inspect the pinned verifier's text configuration, tokenizer, weight index and the installed vLLM implementation. Identify the text width, vocabulary rows, embedding and output weights, mask ID and available feature layers. For looped models, resolve the runtime's layer numbering before picking taps.

Use a matching recipe if present. Otherwise adapt the committed DFlash example in a run-specific directory. Keep paper choices where specified. Label choices inferred from another model as starting values. Record the actual snapshot and recipe with the run. If the installed runtime cannot extract the requested features, identify that specific blocker before allocating a training job.

## 2. Start at the user's current data stage

Default to the full **OpenPerfectBlend v1** train split (`mlabonne/open-perfectblend`, revision `af60f3c18201652a83a93f46fcfee1b646ba3df7`) unless the user supplies another dataset. Regenerate every assistant turn with the chosen verifier. Preserve complete conversations without truncation and account for any incomplete rows before training.

Keep benchmark prompts separate from training and validation. When evaluation is requested, pass the full splits below to `speculators-evaluation`. Preserve the original prompts and both MT-Bench turns. Skip evaluation for a training-only request.

| Benchmark | Hugging Face dataset             | Split or source      |         Examples |
| --------- | -------------------------------- | -------------------- | ---------------: |
| GSM8K     | `openai/gsm8k`                   | `main` test          |            1,319 |
| MATH-500  | `HuggingFaceH4/MATH-500`         | test                 |              500 |
| HumanEval | `openai/openai_humaneval`        | test                 |              164 |
| MBPP      | `google-research-datasets/mbpp`  | `full` test          |              500 |
| MT-Bench  | `HuggingFaceH4/mt_bench_prompts` | `raw/question.jsonl` | 80 conversations |
| SWE-Bench | `princeton-nlp/SWE-bench`        | test                 |            2,294 |

Choose the next step based on the available data.

- Prepared training data from the same verifier and template can go directly to training.
- For existing on-policy conversations or token rows, use `speculators prepare-data`. See `docs/cli/prepare_data.md`.
- For raw prompts, regenerate assistant turns with the verifier first. See `docs/cli/response_regeneration.md`. Keep the regenerated data for reuse across both stages.

Response generation produces the training tokens once. Online extraction produces hidden states for those tokens during training. A change of verifier generally requires regenerating the responses.

## 3. Size the run

Use the available devices, memory, sequence lengths and disk space to pick the verifier tensor parallel size and trainer count. Reserve separate GPUs for the verifier and trainer on each node. Budget for verifier weights and KV cache, temporary transfers, prepared data, both sets of checkpoints and the frozen teacher during Stage II. Online extraction avoids storing the whole corpus of hidden states.

Set the training token budget from the prepared data. Allow one additional token in the extraction server's context. Respect the user's truncation policy. If all rows must fit and the hardware cannot accommodate them, report the limiting length and alternatives before changing the dataset.

## 4. Configure both stages

Use `docs/user_guide/algorithms/dstill.md` and the checkout's CLI as the source of truth. Use the same verifier, layer IDs in the same order, prepared split, sequence budget and fixed-anchor settings across stages. Stage I trains the partial-mask teacher. Stage II loads the teacher checkpoint via `--dstill-teacher-path`, inherits its architecture and distills its refinement trajectories online.

Use the existing checkpoint handoff in the launcher. Keep the extraction server's `--include-last-layer`, shared writable `--hidden-states-path` and `--provenance-dir`. The trainer uses `--on-missing generate` and a node-local `--vllm-endpoint` ending in `/v1`.

## 5. Launch and hand off

For a single host use the matching online example or its run-specific adaptation. For multiple hosts use the user's existing job launcher with a verifier per host, common distributed rendezvous and accessible checkpoints. A separate standalone launch on every node would train independent models.

For a command-only request, return the resolved command and assumptions. For an authorized launch, use a fresh output path and the requested execution environment. Check the job ID and first advancing training steps. If still queued, report that state. On startup failure, inspect the first actionable error before retrying and avoid duplicate jobs. Return the job or process ID, GPU allocation, log location and teacher and student output paths. End there unless the user requests further work.
