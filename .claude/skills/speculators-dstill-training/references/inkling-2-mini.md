# Inkling 2 Mini on OpenPerfectBlend

This example adapts the single-host online launcher in `examples/train/dstill_gemma4_26b_online.sh`. The Inkling draft settings below are a starting recipe. End-to-end Inkling training has not been verified.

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

Check the effective layer count in the installed trainer and launcher before launching. At Speculators commit `02a9bc7`, `scripts/launch_vllm.py::_build_train_cmd`, `src/speculators/models/utils.py::resolve_target_layer_ids` and `src/speculators/train/cli.py::_dstill_capture_layers` use the verifier's `num_hidden_layers`. If that resolves to 24, the first two reject visits 41 and 48 and the third expects an extra feature. Use a version with loop-aware capture or adapt all three to use 48 visits for capture bounds and the final-state ID. Keep 24 physical layers for loading the model. Do not remap visits to physical IDs or append a fifth feature.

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

## Adapt the existing recipe

Create the following run-local files under `$WORK/recipe` when a matching Inkling launcher is absent. Keep these outside the fresh training output directory. Preserve the source files in the checkout.

1. Derive `inkling.json` from `scripts/dstill/gemma4-26b.json`. Keep the Qwen3-style DFlash decoder. Set `hidden_size=2304`, `vocab_size=201024` after confirming the tensor rows, and use Inkling special token IDs. Remove inapplicable Gemma IDs. Match the bundled draft's 3 layers, 24 attention heads, 8 KV heads, head dimension 128, intermediate size 9216, RoPE theta 1000000, RMS epsilon 1e-6 and context limit 1048576. Set `layer_types` to `["sliding_attention", "full_attention", "sliding_attention"]`, `sliding_window=1024` and `max_window_layers=3`. Keep bidirectional attention. These are initialization choices for a new DFlash architecture. The [bundled weights](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/mtp.safetensors) include a dedicated mask embedding, feature fusion weights and a rank-256 recurrent Markov head. Do not load them as a DFlash teacher or infer a mask token ID from the embedding.
2. Copy `scripts/dstill/gemma4.sh` to `inkling.sh`. Rename `gemma4_args` to `inkling_args` and `GEMMA4_TAPS` to `INKLING_TAPS`. Set the array to `(5 23 41 48)` once the capture path supports visits. Point the decoder path at the sibling `inkling.json`. Remove `--mask-token-id 4` and let `src/speculators/train/utils.py::resolve_mask_token_id` resolve the tokenizer-specific ID unless an explicit compatible ID is known. Replace Gemma-specific comments. Keep block size 16 and eight refinement passes for the paper-style DStill run, along with the existing student objective and curriculum. The bundled DSpark uses block size 8. Treat that as a separate experiment.
3. Copy `examples/train/dstill_gemma4_26b_online.sh` to `train.sh`. Source `"$WORK/recipe/inkling.sh"`, update both function calls and the tap array name, and replace the Gemma output default and comments. Keep the existing verifier launch with `--provenance-dir`, training commands, cleanup and validation handoff. Run `bash -n` on each shell file separately.

## Launch on one host

For an eight-GPU allocation, a starting split is two GPUs for extraction and six for training if memory permits. The five teacher and three student epochs below are inherited experiment defaults. Use a new run name for each launch. The parent log stays outside the output directory because the launcher creates that directory itself.

```bash
set -o pipefail
export OUTPUT_DIR="$WORK/inkling-opb-01"
export VERIFIER_GPUS=0,1 TRAIN_GPUS=2,3,4,5,6,7
export TEACHER_EPOCHS=5 STUDENT_EPOCHS=3
bash "$WORK/recipe/train.sh" 2>&1 | tee "$OUTPUT_DIR.log"
```

Run inside the allocated job or a persistent shell. The verifier writes `$OUTPUT_DIR/verifier.log`. The default teacher handoff is `$OUTPUT_DIR/teacher/4` and the last student checkpoint is `$OUTPUT_DIR/student/2`. Epoch directories are zero-based.
