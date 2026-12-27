"""DStill: trajectory consistency distillation for one-step DFlash drafting.

Implements the two-stage recipe of Kulkarni et al., "DStill: Trajectory
Consistency Distillation for Accelerated One-Step Drafting in Block Diffusion
Speculative Decoding" (arXiv:2610.27379) on top of :class:`DFlashDraftModel`:

* **Stage I (``teacher``)** trains the drafter to complete partially revealed
  blocks (paper Sec. 3.2, App. B.1) with hard cross-entropy on the reference
  tokens, normalised per block (Eq. 6).
* **Stage II (``student``)** distils the frozen teacher's K-pass greedy
  confidence-guided refinement (Alg. 1) into one-pass drafting (Alg. 2): the
  student sees a root-biased state of the teacher trajectory (Eq. 8, 9) and is
  trained on endpoint CE plus top-k + tail KD against the committing-pass
  distribution (Eq. 3, 10), with optional reference-agreement weights (Eq. 11).

The teacher trajectory is rolled out online every step instead of being read
from an offline record. With a frozen teacher and greedy commits the rollout is
a deterministic function of (hidden states, block), so it yields the same
records as the paper's offline collection up to floating-point tie-breaks; with
``anchor_seed`` the set of training blocks per sample is fixed across epochs as
well, so each block keeps one endpoint while its input state is resampled.

The student is an ordinary ``dflash`` checkpoint: inference is unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch

from speculators.models.metrics import (
    compute_accepted_length_counts,
    compute_accuracy_multi_step,
)
from speculators.models.utils import conditional_torch_compile

if TYPE_CHECKING:
    from speculators.models.dflash.core import DFlashDraftModel

__all__ = [
    "DStillOptions",
    "anchor_priority",
    "commit_counts",
    "gather_log_softmax",
    "greedy_refine",
    "mask_count_weight",
    "quality_weights",
    "reveal_levels",
    "root_probability",
    "run_dstill",
    "topk_tail_kl",
]

DStillStage = Literal["teacher", "student", "eval"]

_TAIL_EPS = 1e-6
_MIN_BLOCK_SIZE = 2


@dataclass(frozen=True)
class DStillOptions:
    """Static DStill settings handed to the model through the trainer kwargs."""

    stage: DStillStage
    refine_steps: int = 8
    kd_alpha: float = 0.2
    kd_topk: int = 16
    p_root_start: float = 0.5
    p_root_end: float = 0.85
    p_root_warmup: float = 0.10
    p_root_cooldown: float = 0.30
    mask_count_alpha: float = 0.0
    position_decay_gamma: float | None = None
    quality_weight_first: float | None = None
    quality_weight_decay: float | None = None
    anchor_seed: int | None = 0
    # Validation only: also score the K-pass greedy refinement of this model.
    eval_refine: bool = False


# ---------------------------------------------------------------------------
# Schedules (pure functions)
# ---------------------------------------------------------------------------


def commit_counts(block_size: int, num_steps: int) -> list[int]:
    """Positions committed at each refinement pass (paper Eq. 4).

    ``n_t = ceil((B - |c_t|) / (K - t + 1))`` where ``|c_t|`` counts the anchor
    plus every earlier commit. Depends only on ``t``, so every block follows the
    same schedule and the counts sum to ``B - 1``.
    """
    if block_size < _MIN_BLOCK_SIZE or num_steps < 1:
        raise ValueError(
            f"Need block_size >= 2 and num_steps >= 1, got {block_size}, {num_steps}"
        )
    committed = 1
    counts = []
    for t in range(1, num_steps + 1):
        n = math.ceil((block_size - committed) / (num_steps - t + 1))
        counts.append(n)
        committed += n
    return counts


def reveal_levels(block_size: int, num_steps: int) -> list[float]:
    """Stage-I reveal probabilities ``R`` (paper Eq. 5).

    Each level matches the expected number of visible future tokens at the
    input of one refinement pass; fully committed levels are excluded.
    """
    levels = []
    committed = 1
    for n in commit_counts(block_size, num_steps):
        if committed < block_size:
            levels.append((committed - 1) / (block_size - 1))
        committed += n
    return levels


def root_probability(
    progress: torch.Tensor | float,
    start: float = 0.5,
    end: float = 0.85,
    warmup: float = 0.10,
    cooldown: float = 0.30,
) -> torch.Tensor:
    """Root-state sampling probability over training progress (paper Eq. 9)."""
    if warmup < 0 or cooldown < 0 or warmup + cooldown >= 1:
        raise ValueError(
            f"Need warmup, cooldown >= 0 and warmup + cooldown < 1, "
            f"got {warmup}, {cooldown}"
        )
    rho = torch.as_tensor(progress, dtype=torch.float32).clamp(0.0, 1.0)
    u = ((rho - warmup) / (1.0 - cooldown - warmup)).clamp(0.0, 1.0)
    s = (1.0 - torch.cos(math.pi * u)) / 2.0
    return start + (end - start) * s


def mask_count_weight(
    num_masked: torch.Tensor, block_size: int, alpha: float
) -> torch.Tensor:
    """Per-block weight emphasising heavily masked blocks (paper Eq. 7)."""
    if alpha == 0:
        return torch.ones_like(num_masked, dtype=torch.float32)
    span = block_size - 1
    j = torch.arange(1, block_size, dtype=torch.float32, device=num_masked.device)
    denom = ((j / span) ** alpha).mean()
    return (num_masked.float() / span) ** alpha / denom


def anchor_priority(
    sample_ids: torch.Tensor, position_ids: torch.Tensor, seed: int
) -> torch.Tensor:
    """Deterministic pseudo-random priority in ``[0, 1)`` per (sample, position).

    Selecting anchors by this priority instead of ``randperm`` keeps the set of
    training blocks of each sample fixed across epochs (the paper records one
    trajectory per training block and revisits it every epoch).
    """
    m = 2_147_483_647  # 2**31 - 1: products below stay inside int64
    h = (
        sample_ids.long() * 1_000_003 + position_ids.long() * 7_919 + seed * 104_729
    ) % m
    for a in (48_271, 69_621, 16_807):
        h = (h * a + 12_345) % m
        h = h ^ (h >> 11)
    return h.to(torch.float64).div(m).to(torch.float32)


# ---------------------------------------------------------------------------
# Vocabulary helpers
# ---------------------------------------------------------------------------


def verifier_to_draft_ids(
    ids: torch.Tensor, t2d: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map verifier-vocab ids to draft-vocab ids; also return in-vocab flags.

    ``d2t`` offsets are monotone, so a verifier token's draft index is its rank
    among the kept tokens: ``cumsum(t2d) - 1``.
    """
    if t2d is None:
        return ids, torch.ones_like(ids, dtype=torch.bool)
    rank = torch.cumsum(t2d.to(torch.long), dim=0) - 1
    in_vocab = t2d[ids]
    return torch.where(in_vocab, rank[ids], torch.zeros_like(ids)), in_vocab


def draft_to_verifier_ids(ids: torch.Tensor, d2t: torch.Tensor | None) -> torch.Tensor:
    """Map draft-vocab ids back to verifier-vocab ids (``d2t`` offsets)."""
    if d2t is None:
        return ids
    return ids + d2t[ids]


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------


@conditional_torch_compile
def _row_logsumexp(logits: torch.Tensor) -> torch.Tensor:
    """fp32 log-sum-exp per row; compiled so the upcast fuses into the reduction
    instead of materialising an fp32 ``[N, V]`` copy."""
    return torch.logsumexp(logits.float(), dim=-1)


@conditional_torch_compile
def _softmax_backward(
    logits: torch.Tensor, lse: torch.Tensor, row_sum: torch.Tensor
) -> torch.Tensor:
    """``-softmax(logits) * row_sum`` in the logits dtype, fused in one pass."""
    return (-(logits.float() - lse[:, None]).exp() * row_sum[:, None]).to(logits.dtype)


class _GatherLogSoftmax(torch.autograd.Function):
    """``log_softmax(logits)[ids]`` without materialising a ``[N, V]`` copy.

    Forward keeps only the per-row log-sum-exp; backward recomputes the
    softmax in one fused pass and adds the one-hot terms with a scatter.
    """

    @staticmethod
    def forward(ctx, logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        lse = _row_logsumexp(logits)
        out = logits.gather(1, ids).float() - lse[:, None]
        ctx.save_for_backward(logits, ids, lse)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        logits, ids, lse = ctx.saved_tensors
        grad_in = _softmax_backward(logits, lse, grad_out.sum(dim=-1))
        grad_in.scatter_add_(1, ids, grad_out.to(grad_in.dtype))
        return grad_in, None


@torch.compiler.disable
def gather_log_softmax(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Log-probabilities of ``ids`` ``[N, m]`` under ``softmax(logits)`` ``[N, V]``."""
    return _GatherLogSoftmax.apply(logits, ids)


def topk_tail_kl(
    teacher_logp: torch.Tensor,  # [N, k], full-softmax log-probs of the top-k ids
    student_logp: torch.Tensor,  # [N, k], student log-probs of the same ids
) -> torch.Tensor:
    """``KL(Q_end || P)`` over the teacher's top-k ids plus one tail bucket (Eq. 10)."""
    q = teacher_logp.float().exp()
    q_other = (1.0 - q.sum(-1)).clamp_min(0.0)
    p_other = (1.0 - student_logp.exp().sum(-1)).clamp_min(_TAIL_EPS)
    kl_top = (q * (teacher_logp.float() - student_logp)).sum(-1)
    kl_tail = torch.where(
        q_other > 0,
        q_other * (torch.log(q_other.clamp_min(_TAIL_EPS)) - torch.log(p_other)),
        torch.zeros_like(q_other),
    )
    return kl_top + kl_tail


def quality_weights(
    endpoint: torch.Tensor,  # [A, B] verifier-vocab endpoint tokens
    reference: torch.Tensor,  # [A, B] verifier-vocab reference tokens
    scored: torch.Tensor,  # [A, B] bool, scored non-anchor positions
    w_first: float,
    decay: float | None,
) -> torch.Tensor:
    """Reference-agreement position weights (paper Eq. 11)."""
    num_blocks, block_size = endpoint.shape
    pos = torch.arange(block_size, device=endpoint.device).expand(num_blocks, -1)
    mismatch = (endpoint != reference) & scored
    first = torch.where(mismatch, pos, torch.full_like(pos, block_size)).min(-1).values
    first = first[:, None]
    after = (pos - first).clamp_min(0).float()
    tail = w_first * (decay**after if decay is not None else torch.ones_like(after))
    weights = torch.where(pos < first, torch.ones_like(after), tail)
    return torch.where(pos == first, torch.full_like(after, w_first), weights)


# ---------------------------------------------------------------------------
# Teacher rollout (Algorithm 1)
# ---------------------------------------------------------------------------


@dataclass
class Trajectory:
    """Greedy refinement record for every anchored block (paper App. B.2)."""

    endpoint: torch.Tensor  # [A, B] draft-vocab endpoint x0 (slot 0 unused)
    endpoint_verifier: torch.Tensor  # [A, B] verifier-vocab endpoint, slot 0 anchor
    commit_pass: torch.Tensor  # [A, B] kappa; 0 for the anchor
    topk_ids: torch.Tensor  # [A, B, k] draft ids at the committing pass
    topk_logp: torch.Tensor  # [A, B, k] their full-softmax log-probs


@torch.no_grad()
def _row_stats(
    logits: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-row (confidence, argmax, top-k ids, top-k log-probs).

    ``topk`` runs on the logits in their own dtype: the values are exact, so
    there is no need for an fp32 copy of the ``[N, V]`` logits.
    """
    lse = _row_logsumexp(logits)
    vals, ids = logits.topk(k, dim=-1)
    top_logp = vals.float() - lse[:, None]
    return top_logp[:, 0].exp(), ids[:, 0], ids, top_logp


@torch.no_grad()
def greedy_refine(
    model: DFlashDraftModel,
    fc_output: torch.Tensor,
    ctx: dict,
    anchor_tokens: torch.Tensor,  # [A] verifier-vocab anchor tokens
    num_steps: int,
    topk: int,
    **layer_kwargs,
) -> Trajectory:
    """Run ``model``'s K-pass greedy confidence-guided refinement (Algorithm 1).

    Each pass commits the ``n_t`` most confident masked positions (Eq. 4) with
    their greedy token; committed tokens are never revised.
    """
    block_size = model.block_size
    num_blocks = anchor_tokens.shape[0]
    device = anchor_tokens.device
    mask_id = model.mask_token_id

    block_ids = torch.full(
        (num_blocks, block_size), mask_id, dtype=torch.long, device=device
    )
    block_ids[:, 0] = anchor_tokens
    committed = torch.zeros(num_blocks, block_size, dtype=torch.bool, device=device)
    committed[:, 0] = True
    commit_pass = torch.zeros(num_blocks, block_size, dtype=torch.long, device=device)
    endpoint = torch.zeros(num_blocks, block_size, dtype=torch.long, device=device)
    topk_ids = torch.zeros(
        num_blocks, block_size, topk, dtype=torch.long, device=device
    )
    topk_logp = torch.zeros(
        num_blocks, block_size, topk, dtype=torch.float32, device=device
    )

    for t, n_t in enumerate(commit_counts(block_size, num_steps), start=1):
        if n_t <= 0:
            continue
        _, logits = model.draft_logits(
            fc_output, block_ids.view(1, -1), ctx, **layer_kwargs
        )
        conf, argmax, ids, logp = _row_stats(logits.view(-1, logits.shape[-1]), topk)
        conf = conf.view(num_blocks, block_size).masked_fill(committed, -1.0)
        chosen = conf.topk(min(n_t, block_size - 1), dim=-1).indices
        newly = torch.zeros_like(committed).scatter_(1, chosen, True) & ~committed

        argmax = argmax.view(num_blocks, block_size)
        endpoint = torch.where(newly, argmax, endpoint)
        block_ids = torch.where(
            newly, draft_to_verifier_ids(argmax, model.d2t), block_ids
        )
        commit_pass = torch.where(newly, torch.full_like(commit_pass, t), commit_pass)
        newly_k = newly[..., None]
        topk_ids = torch.where(newly_k, ids.view(num_blocks, block_size, -1), topk_ids)
        topk_logp = torch.where(
            newly_k, logp.view(num_blocks, block_size, -1), topk_logp
        )
        committed |= newly

    return Trajectory(endpoint, block_ids, commit_pass, topk_ids, topk_logp)


# ---------------------------------------------------------------------------
# Stage objectives
# ---------------------------------------------------------------------------


def _accuracy_metrics(
    pred: torch.Tensor,  # [A, B]
    target: torch.Tensor,  # [A, B]
    scored: torch.Tensor,  # [A, B] bool
    block_size: int,
) -> dict[str, torch.Tensor]:
    pos_idx = torch.arange(block_size, device=pred.device).expand_as(pred)
    correct, total = compute_accuracy_multi_step(
        pred.reshape(1, -1),
        target.reshape(1, -1),
        scored.reshape(1, -1),
        pos_idx.reshape(1, -1),
        block_size,
    )
    metrics = {
        "full_acc_sum": correct[1:].sum(),
        "full_acc_total": total[1:].sum(),
    }
    for pos in range(1, block_size):
        metrics[f"position_{pos}_acc_sum"] = correct[pos]
        metrics[f"position_{pos}_acc_total"] = total[pos]
    return metrics


def teacher_objective(
    model: DFlashDraftModel,
    logits: torch.Tensor,  # [A, B, V]
    reference: torch.Tensor,  # [A, B] verifier-vocab reference tokens
    scored: torch.Tensor,  # [A, B] bool: still-masked, scored, in-vocab
    opts: DStillOptions,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Stage-I per-block normalised hard CE on reference tokens (Eq. 6, 7)."""
    num_blocks, block_size, vocab = logits.shape
    labels, _ = verifier_to_draft_ids(reference, model.t2d)
    logp = gather_log_softmax(logits.reshape(-1, vocab), labels.reshape(-1, 1))
    ce = -logp.view(num_blocks, block_size)

    pos = torch.arange(block_size, device=logits.device, dtype=torch.float32)
    if opts.position_decay_gamma is not None:
        w_pos = torch.exp(-(pos - 1).clamp_min(0) / opts.position_decay_gamma)
    else:
        w_pos = torch.ones_like(pos)
    w = w_pos[None, :] * scored.float()
    denom = w.sum(-1)
    nonempty = denom > 0
    block_loss = (w * ce).sum(-1) / denom.clamp_min(1e-12)
    w_block = mask_count_weight(scored.sum(-1), block_size, opts.mask_count_alpha)
    num_nonempty = nonempty.sum()
    loss = (w_block * block_loss * nonempty).sum() / num_nonempty.clamp_min(1)

    ones = torch.ones((), device=logits.device)
    metrics = {
        "loss_sum": loss.detach() * num_nonempty,
        "loss_total": num_nonempty,
        "masked_frac_sum": scored.sum().float(),
        "masked_frac_total": (num_blocks * (block_size - 1)) * ones,
    }
    metrics.update(
        _accuracy_metrics(logits.detach().argmax(-1), labels, scored, block_size)
    )
    return loss, metrics


def student_objective(
    logits: torch.Tensor,  # [A, B, V]
    traj: Trajectory,
    reference: torch.Tensor,  # [A, B] verifier-vocab reference tokens
    scored: torch.Tensor,  # [A, B] bool: still-masked & scored
    is_root: torch.Tensor,  # [A] bool
    opts: DStillOptions,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Stage-II endpoint CE + top-k KD on still-masked positions (Eq. 3, 10, 12)."""
    num_blocks, block_size, vocab = logits.shape
    k = traj.topk_ids.shape[-1]
    ids = torch.cat([traj.endpoint[..., None], traj.topk_ids], dim=-1)
    logp = gather_log_softmax(logits.reshape(-1, vocab), ids.reshape(-1, k + 1))
    logp = logp.view(num_blocks, block_size, k + 1)
    ce = -logp[..., 0]
    kd = topk_tail_kl(traj.topk_logp, logp[..., 1:])
    per_pos = (1.0 - opts.kd_alpha) * ce + opts.kd_alpha * kd

    weights = scored.float()
    if opts.quality_weight_first is not None:
        weights = weights * quality_weights(
            traj.endpoint_verifier,
            reference,
            scored,
            opts.quality_weight_first,
            opts.quality_weight_decay,
        )
    denom = weights.sum()
    loss = (weights * per_pos).sum() / denom.clamp_min(1e-12)

    ones = torch.ones((), device=logits.device)
    w_sum = denom.detach()
    metrics = {
        "loss_sum": loss.detach() * w_sum,
        "loss_total": w_sum,
        "ce_loss_sum": (weights * ce).sum().detach(),
        "ce_loss_total": w_sum,
        "kd_loss_sum": (weights * kd).sum().detach(),
        "kd_loss_total": w_sum,
        "root_frac_sum": is_root.float().sum(),
        "root_frac_total": num_blocks * ones,
    }
    metrics.update(
        _accuracy_metrics(logits.detach().argmax(-1), traj.endpoint, scored, block_size)
    )
    return loss, metrics


def accepted_length_metrics(
    pred: torch.Tensor,  # [A, B] draft-vocab predictions
    target: torch.Tensor,  # [A, B] draft-vocab targets
    valid: torch.Tensor,  # [A, B] bool
    prefix: str,
) -> dict[str, torch.Tensor]:
    """Greedy accepted length (with bonus token) over the non-anchor slots."""
    eal_sum, eal_total = compute_accepted_length_counts(
        (pred == target)[:, 1:], valid[:, 1:]
    )
    return {f"{prefix}_sum": eal_sum, f"{prefix}_total": eal_total}


# ---------------------------------------------------------------------------
# Stage steps
# ---------------------------------------------------------------------------


def _block_view(values: torch.Tensor, ctx: dict, block_size: int) -> torch.Tensor:
    """Gather a ``[1, T]`` per-position tensor into ``[A, B]`` block slots."""
    return values[0, ctx["anchored_block_indices"]].view(-1, block_size)


def _same_document(
    document_ids: torch.Tensor, ctx: dict, block_size: int
) -> torch.Tensor:
    docs = _block_view(document_ids, ctx, block_size)
    return docs == docs[:, :1]


def _scored_slots(
    model: DFlashDraftModel,
    loss_mask: torch.Tensor,
    document_ids: torch.Tensor,
    ctx: dict,
) -> torch.Tensor:
    """Slots that may be supervised: scored, non-anchor, valid anchor, and in the
    anchor's document (packed sequences otherwise leak the next document)."""
    block_size = model.block_size
    aligned = model.aligned_loss_mask(loss_mask, ctx).view(-1, block_size).bool()
    return aligned & _same_document(document_ids, ctx, block_size)


@conditional_torch_compile
def _teacher_step(
    model: DFlashDraftModel,
    opts: DStillOptions,
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    document_ids: torch.Tensor,
    position_ids: torch.Tensor | None,
    max_anchors: int,
    priority: torch.Tensor | None,
    **kwargs,
):
    """Stage I: one forward on partially revealed reference blocks (App. B.1)."""
    block_size = model.block_size
    ctx = model.prepare_context(
        hidden_states, loss_mask, document_ids, position_ids, max_anchors, priority
    )
    reference = _block_view(input_ids, ctx, block_size)
    device = reference.device

    levels = torch.tensor(reveal_levels(block_size, opts.refine_steps), device=device)
    level = levels[torch.randint(levels.numel(), (max_anchors,), device=device)]
    reveal = torch.rand(max_anchors, block_size, device=device) < level[:, None]
    reveal[:, 0] = True  # the anchor is always visible
    # Noncausal attention can read revealed slots even when their loss is masked.
    reveal &= _same_document(document_ids, ctx, block_size)
    block = torch.where(
        reveal, reference, torch.full_like(reference, model.mask_token_id)
    )

    _, logits = model.draft_logits(
        model.compute_fc(hidden_states), block.view(1, -1), ctx, **kwargs
    )
    _, in_vocab = verifier_to_draft_ids(reference, model.t2d)
    scored = _scored_slots(model, loss_mask, document_ids, ctx) & ~reveal & in_vocab
    return teacher_objective(
        model, logits.view(max_anchors, block_size, -1), reference, scored, opts
    )


@conditional_torch_compile
def _student_step(
    model: DFlashDraftModel,
    teacher: DFlashDraftModel,
    opts: DStillOptions,
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    document_ids: torch.Tensor,
    position_ids: torch.Tensor | None,
    max_anchors: int,
    priority: torch.Tensor | None,
    p_root: torch.Tensor,
    **kwargs,
):
    """Stage II: distil the teacher's trajectory endpoint into one pass (Alg. 2)."""
    block_size = model.block_size
    ctx = model.prepare_context(
        hidden_states, loss_mask, document_ids, position_ids, max_anchors, priority
    )
    reference = _block_view(input_ids, ctx, block_size)
    device = reference.device

    traj = greedy_refine(
        teacher,
        teacher.compute_fc(hidden_states),
        ctx,
        reference[:, 0],
        opts.refine_steps,
        opts.kd_topk,
        **kwargs,
    )

    # Root-biased state sampling (App. B.3): root with probability p_root,
    # otherwise t ~ U{2..kappa_max}; blocks without intermediate states use root.
    kappa_max = traj.commit_pass.max(dim=-1).values
    is_root = (torch.rand(max_anchors, device=device) < p_root) | (
        kappa_max < _MIN_BLOCK_SIZE
    )
    offset = torch.floor(
        torch.rand(max_anchors, device=device) * (kappa_max - 1).clamp_min(1)
    ).long()
    t = torch.where(is_root, torch.ones_like(kappa_max), 2 + offset)
    visible = traj.commit_pass < t[:, None]  # Eq. 8; the anchor has kappa 0
    block = torch.where(
        visible,
        traj.endpoint_verifier,
        torch.full_like(traj.endpoint_verifier, model.mask_token_id),
    )

    _, logits = model.draft_logits(
        model.compute_fc(hidden_states), block.view(1, -1), ctx, **kwargs
    )
    scored = _scored_slots(model, loss_mask, document_ids, ctx) & ~visible
    return student_objective(
        logits.view(max_anchors, block_size, -1),
        traj,
        reference,
        scored,
        is_root,
        opts,
    )


@conditional_torch_compile
def _eval_step(
    model: DFlashDraftModel,
    opts: DStillOptions,
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    verifier_last_hidden_states: torch.Tensor,
    document_ids: torch.Tensor,
    position_ids: torch.Tensor | None,
    max_anchors: int,
    priority: torch.Tensor | None,
    loss_config,
    gamma: float,
    **kwargs,
):
    """Validation: one-pass drafting from the root, scored against the verifier.

    Matches what inference measures. With ``eval_refine`` it also scores the
    model's own K-pass greedy refinement (``refine{K}_eal``), which gives the
    paper's teacher-gain recovery when compared across stages.
    """
    from speculators.models.dflash.metrics import compute_metrics  # noqa: PLC0415

    block_size = model.block_size
    ctx = model.prepare_context(
        hidden_states, loss_mask, document_ids, position_ids, max_anchors, priority
    )
    fc_output = model.compute_fc(hidden_states)
    targets = model.compute_targets(verifier_last_hidden_states, ctx)
    _, logits = model.draft_logits(
        fc_output, model.anchor_block_token_ids(input_ids, ctx), ctx, **kwargs
    )
    scored = _scored_slots(model, loss_mask, document_ids, ctx)
    loss, metrics = compute_metrics(
        logits,
        targets,
        scored.reshape(1, -1).to(logits.dtype),
        block_size,
        gamma=gamma,
        loss_config=loss_config,
        per_position_loss_weight="fixed-exp-decay",
        sample_from_anchor=False,
    )
    if opts.eval_refine:
        traj = greedy_refine(
            model,
            fc_output,
            ctx,
            _block_view(input_ids, ctx, block_size)[:, 0],
            opts.refine_steps,
            1,
            **kwargs,
        )
        target_ids = targets.argmax(dim=-1).view(-1, block_size)
        refined = f"refine{opts.refine_steps}"
        first = scored[:, 1]
        metrics[f"{refined}_position_1_acc_sum"] = (
            (traj.endpoint[:, 1] == target_ids[:, 1]) & first
        ).sum()
        metrics[f"{refined}_position_1_acc_total"] = first.sum()
        # Aggregate over all scored slots before counting distinct predictions.
        for name, ids in (
            ("root", logits.argmax(-1)),
            (refined, traj.endpoint),
            ("verifier", target_ids),
        ):
            counts = logits.new_zeros(logits.shape[-1], dtype=torch.float32)
            metrics[f"{name}_token_histogram"] = counts.scatter_add_(
                0, ids.flatten().long(), scored.flatten().float()
            )
        metrics.update(
            accepted_length_metrics(
                traj.endpoint, target_ids, scored, f"refine{opts.refine_steps}_eal"
            )
        )
    return loss, metrics


def run_dstill(
    model: DFlashDraftModel,
    opts: DStillOptions,
    *,
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    verifier_last_hidden_states: torch.Tensor,
    document_ids: torch.Tensor,
    position_ids: torch.Tensor | None,
    max_anchors: int,
    loss_config,
    gamma: float,
    sample_ids: torch.Tensor | None,
    training_progress: torch.Tensor | None,
    **kwargs,
):
    """Dispatch one DStill training or validation step; returns the model API
    triple ``(None, loss, metrics)``."""
    if model.config.sample_from_anchor:
        raise ValueError("DStill requires sample_from_anchor=False (fixed anchor).")
    priority = None
    if opts.anchor_seed is not None:
        if sample_ids is None or position_ids is None:
            raise ValueError(
                "DStill fixed anchors need per-position sample_ids and position_ids "
                "in the batch."
            )
        priority = anchor_priority(sample_ids, position_ids, opts.anchor_seed)
    common = {
        "hidden_states": hidden_states,
        "input_ids": input_ids,
        "loss_mask": loss_mask,
        "document_ids": document_ids,
        "position_ids": position_ids,
        "max_anchors": max_anchors,
        "priority": priority,
    }

    if opts.stage == "teacher":
        loss, metrics = _teacher_step(model, opts, **common, **kwargs)
    elif opts.stage == "student":
        teacher = model.__dict__.get("dstill_teacher")
        if teacher is None:
            raise ValueError(
                "DStill student stage needs a teacher; see attach_dstill_teacher."
            )
        if teacher.lm_head.weight.device != hidden_states.device:
            teacher.to(hidden_states.device)
        progress = (
            training_progress
            if training_progress is not None
            else torch.ones((), device=hidden_states.device)
        )
        p_root = root_probability(
            progress,
            opts.p_root_start,
            opts.p_root_end,
            opts.p_root_warmup,
            opts.p_root_cooldown,
        ).to(hidden_states.device)
        loss, metrics = _student_step(
            model, teacher, opts, **common, p_root=p_root, **kwargs
        )
    elif opts.stage == "eval":
        loss, metrics = _eval_step(
            model,
            opts,
            **common,
            verifier_last_hidden_states=verifier_last_hidden_states,
            loss_config=loss_config,
            gamma=gamma,
            **kwargs,
        )
    else:
        raise ValueError(f"Unknown DStill stage: {opts.stage!r}")
    return None, loss, metrics
