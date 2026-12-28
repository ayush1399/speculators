# Inkling 2 Mini on OpenPerfectBlend

Use `examples/train/dstill_inkling_2_mini_online.sh` with the pinned local verifier and a prepared dataset. The recipe initializes a new DFlash teacher and trains the student from its final validated checkpoint.

## Resolve the model

Reuse a local snapshot if available. For this example, set `WORK` to a writable absolute directory and run from the repository root in the Speculators training environment.

```bash
export WORK="${WORK:?Set an absolute workspace path}"
mkdir -p "$WORK"
export MODEL="$WORK/inkling-2-mini"
hf download thinkingmachines/Inkling-2-Mini \
    --revision 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c --local-dir "$MODEL"
```

The [pinned configuration](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/config.json) has a nested `text_config`. Its hidden width is 2304, padded vocabulary is 201024 and unpadded vocabulary is 200058. Use the actual embedding and output tensor row counts for the full vocabulary. The loader in `src/speculators/utils/loading.py` recognizes `llm.embed.weight`, `llm.unembed.weight` and `llm.norm.weight` aliases.

The bundled draft is [Inkling DSpark](https://github.com/vllm-project/vllm/blob/main/vllm/models/inkling2/nvidia/dspark.py). Read the top-level `mtp_config` for the draft dimensions. Use the [loop implementation](https://github.com/vllm-project/vllm/blob/main/vllm/models/inkling2/nvidia/loop.py) to interpret its target IDs. The verifier visits layers 0–5 once, 6–17 three times and 18–23 once. Capture `5 23 41 48` in that order. The first three are zero-based visits before physical layer 5, layer 11 on pass two and layer 17 on pass three. The fourth is the final normalized output after 48 visits. vLLM appends it once when auxiliary capture is active. Use it as both a draft feature and the validation target.

Use Transformers with native `inkling2_loop` support and a vLLM build with loop-aware Inkling auxiliary capture. The smoke test used Transformers 5.27.1, vLLM 0.36.0 and Datasets 5.2.0. The launcher and trainer count 48 visits while retaining 24 physical layers for weight loading. The expected transfer shape per token is four 2304-wide states. Project the fourth directly through the output head for validation. Applying RMSNorm twice changes predictions.

## Prepare the training rows

Skip this section for prepared Inkling data. For raw prompts, use a normal Inkling chat server with token IDs enabled. For example, on two available GPUs with sufficient memory, start the following in a separate shell with the same model path. Choose the context from the prompt and completion budgets.

```bash
CUDA_VISIBLE_DEVICES=0,1 vllm serve "$MODEL" --host 127.0.0.1 --port 8000 \
    --tensor-parallel-size 2 --dtype bfloat16 --max-model-len "${CONTEXT:?}"
```

Use the [training and evaluation defaults](../SKILL.md#2-start-at-the-users-current-data-stage). For the pinned OpenPerfectBlend v1 run, export the full train split from the specified revision as conversation JSONL and set `OPB_JSONL` to its path. The registered `open-perfectblend` preset does not pin that revision. Set `MAX_TOKENS` explicitly. The regeneration CLI's default 8192 can cut off long answers. For a full untruncated run, account for prompt length and the CLI's total-token cutoff for multi-turn inputs. Inspect failure and truncation counts, including `metadata.finish_reason`, and resolve incomplete conversations before preparation. A successful exit alone does not prove coverage.

```bash
speculators regenerate-responses --dataset "${OPB_JSONL:?Set the pinned conversation JSONL path}" \
    --endpoint http://127.0.0.1:8000/v1/chat/completions \
    --model "$MODEL" --max-tokens "${MAX_TOKENS:?}" \
    --outfile "$WORK/inkling-opb.jsonl"
```

The output includes `input_ids` and `loss_mask`. Measure token lengths before choosing `TOTAL_SEQ_LEN`. Preparation truncates longer rows. For full coverage choose at least the maximum retained row length, within the model and memory limits.

```bash
export DATA_PATH="$WORK/inkling-opb-prepared"
export TOTAL_SEQ_LEN="${TOTAL_SEQ_LEN:?Set the training token budget}"
speculators prepare-data --model "$MODEL" --data "$WORK/inkling-opb.jsonl" \
    --seq-length "$TOTAL_SEQ_LEN" --output "$DATA_PATH"
```

For natural-language on-policy conversations, add `--render-endpoint http://127.0.0.1:8000` and use the conversation file. Release the regeneration server you started before reusing its GPUs or port.

## Use the Inkling recipe

`scripts/dstill/inkling-2-mini.json` matches the bundled draft's three layers, with local attention over 1024 positions in the first and last layers and full attention in the middle. The native [DSpark checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/mtp.safetensors) uses a dedicated mask embedding and Markov head. The new DFlash teacher uses the first unused embedding row (200058) as its mask. Check that ID is still unused if switching tokenizer revisions.

`scripts/dstill/inkling-2-mini.sh` uses block size 16 and eight refinement passes for DStill. The bundled DSpark's block size is 8. Keep the decoder and tap settings consistent across stages.

## Launch on one host

For an eight-GPU allocation, a starting split is two GPUs for extraction and six for training if memory permits. The five teacher and three student epochs below are inherited experiment defaults. Use a new run name for each launch. The parent log stays outside the output directory because the launcher creates that directory itself.

```bash
set -o pipefail
export OUTPUT_DIR="$WORK/inkling-opb-01"
export VERIFIER_GPUS=0,1 TRAIN_GPUS=2,3,4,5,6,7
export TEACHER_EPOCHS=5 STUDENT_EPOCHS=3
bash examples/train/dstill_inkling_2_mini_online.sh 2>&1 | tee "$OUTPUT_DIR.log"
```

Run inside the allocated job or a persistent shell. The verifier writes `$OUTPUT_DIR/verifier.log`. The default teacher handoff is `$OUTPUT_DIR/teacher/4` and the last student checkpoint is `$OUTPUT_DIR/student/2`. Epoch directories are zero-based.
