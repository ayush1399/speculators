# DStill

DStill is a two-stage training recipe for [DFlash](dflash.md) drafters. It makes a one-pass drafter accept longer prefixes by teaching it what the same drafter would produce with several refinement passes. Inference is unchanged: the result is a plain `dflash` checkpoint, served exactly like any other DFlash drafter.

## Why

A one-pass block-diffusion drafter predicts every masked position from the same input, so each position ignores the tokens chosen at the others. Its draft can mix tokens from incompatible continuations. Refining the block over several passes fixes this: each pass commits the most confident positions, and later passes condition on them. Every extra pass, though, adds drafting latency. DStill moves that refinement into training so that drafting stays one pass.

## How It Works

**Stage I: partial-mask teacher.** Train a DFlash drafter from scratch to complete partially revealed blocks. For each block, draw a reveal level `r` from the levels that a K-pass refinement passes through (`{0, 2/15, ..., 14/15}` for `B=16, K=8`). Reveal each future position with probability `r` using its reference token, and train with cross-entropy on the positions that stay masked. The loss is normalised per block, then averaged over blocks.

**Stage II: trajectory distillation.** Freeze the teacher. On every training block, it runs a K-pass greedy refinement: each pass commits the `ceil(remaining / passes left)` most confident masked positions. This records the final block (the *endpoint*), the pass at which each token was committed, and the teacher's distribution at that pass. The student starts from the teacher's weights and is trained in one pass to predict the endpoint. Its input is a state sampled from the trajectory: with probability `p_root` the anchor-only root used at inference, otherwise a partially committed intermediate state. `p_root` follows a cosine curriculum from 0.5 to 0.85. The loss on still-masked positions is `0.8 * CE(endpoint) + 0.2 * KL(teacher top-16 + tail || student)`.

The teacher rollout runs online inside each training step instead of being collected offline. The teacher is frozen and commits greedily, so the rollout is deterministic and reproduces the paper's offline records up to floating-point tie-breaks. With `--dstill-fixed-anchors` (the default), each sample keeps the same training blocks across epochs. A block's endpoint therefore stays fixed while its input state is resampled, as in the paper.

## Training

Both stages need **offline hidden states** (`--on-missing raise|warn|skip`). Both read one shared cache, so the teacher's trajectories match the context the student sees. A full pipeline is in [`examples/train/dstill_qwen3_8b_ultrachat_offline_5k.sh`](https://github.com/vllm-project/speculators/blob/main/examples/train/dstill_qwen3_8b_ultrachat_offline_5k.sh).

```bash
# Stage I: partial-mask teacher, from scratch
torchrun --standalone --nproc_per_node 4 -m speculators.train \
    --verifier-name-or-path Qwen/Qwen3-8B \
    --data-path ./data --on-missing raise \
    --speculator-type dflash --block-size 16 --num-layers 5 \
    --target-layer-ids 2 18 33 \
    --epochs 10 --save-path ./out/teacher \
    --dstill-stage teacher

# Stage II: one-pass student, initialized from the teacher
torchrun --standalone --nproc_per_node 4 -m speculators.train \
    --verifier-name-or-path Qwen/Qwen3-8B \
    --data-path ./data --on-missing raise \
    --speculator-type dflash \
    --epochs 3 --save-path ./out/student \
    --dstill-stage student \
    --dstill-teacher-path ./out/teacher/checkpoint_best
```

The student initializes from `--dstill-teacher-path` unless `--from-pretrained` is given. DStill uses its own training objectives: `--loss-fn` only sets the validation loss, and `--per-position-loss-weight` is not used.

### Validation metrics

Both stages validate one-pass drafting from the root state against the verifier, the same quantity inference measures: `eal` is the expected accepted length including the bonus token. The teacher stage also reports `refine{K}_eal`, the accepted length of the teacher's own K-pass refinement. The two numbers give the paper's *recovery*: the share of the teacher's refinement gain that the student keeps.

```
recovery = (student eal - teacher eal) / (teacher refine8_eal - teacher eal)
```

If `refine8_eal` is not above `eal` after Stage I, the teacher has nothing to distil.

### Provenance

The student's run directory, and every checkpoint in it, records the teacher next to `train_command.txt`. `teacher_checkpoint_sha256.txt` holds the teacher's checkpoint hashes, and `teacher_train_command.txt` is a copy of the teacher's own train command. Publish them with the student.

### Cost

Stage I costs about the same as a DFlash step. Stage II runs K extra no-grad teacher passes per step. On one GB10 GPU, with a Qwen3-0.6B-sized drafter (5 layers, B=16, full 152k vocab, 4k tokens), steps measured:

| `--max-anchors` | DFlash | Stage I | Stage II |
| --------------- | ------ | ------- | -------- |
| 256             | 189 ms | 154 ms  | 663 ms   |
| 512             | 338 ms | 289 ms  | 1297 ms  |

Lowering `--max-anchors` in Stage II reduces its cost linearly.

## Arguments

| Flag                                                              | Default        | Description                                                                                                     |
| ----------------------------------------------------------------- | -------------- | --------------------------------------------------------------------------------------------------------------- |
| `--dstill-stage`                                                  | `none`         | `teacher` (Stage I) or `student` (Stage II).                                                                    |
| `--dstill-teacher-path`                                           |                | Stage-I checkpoint; required for `student`.                                                                     |
| `--dstill-refine-steps`                                           | `8`            | Refinement passes K: Stage-I reveal levels and Stage-II rollout length.                                         |
| `--dstill-kd-alpha`                                               | `0.2`          | Weight of the KD term against endpoint CE.                                                                      |
| `--dstill-kd-topk`                                                | `16`           | Teacher tokens kept per position for KD; the rest forms one tail bucket.                                        |
| `--dstill-p-root-start` / `--dstill-p-root-end`                   | `0.5` / `0.85` | Root-state probability at the start and end of the curriculum.                                                  |
| `--dstill-p-root-warmup` / `--dstill-p-root-cooldown`             | `0.1` / `0.3`  | Fractions of training held at the start and end values.                                                         |
| `--dstill-mask-count-alpha`                                       | `0`            | Stage I: up-weight heavily masked blocks (`0` disables).                                                        |
| `--dstill-position-decay-gamma`                                   | unset          | Stage I: optional `exp(-(i-1)/gamma)` position weights.                                                         |
| `--dstill-quality-weight-first` / `--dstill-quality-weight-decay` | unset          | Stage II: down-weight positions after the teacher's first disagreement with the reference (e.g. `0.4` / `0.5`). |
| `--dstill-fixed-anchors` / `--no-dstill-fixed-anchors`            | on             | Keep each sample's training blocks fixed across epochs.                                                         |

DStill requires `--speculator-type dflash` with the default `sample_from_anchor=False`.

## Research & Citation

Shreyas Kulkarni, Uttam Gurram, et al. *DStill: Trajectory Consistency Distillation for Accelerated One-Step Drafting in Block Diffusion Speculative Decoding.* arXiv:2610.27379, 2026.

## See Also

- [DFlash](dflash.md): the drafter DStill trains
