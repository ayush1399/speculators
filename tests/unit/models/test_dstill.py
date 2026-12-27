"""DStill (arXiv:2610.27379) schedules, losses, rollout, and stage objectives."""

import copy
import math

import pytest
import torch
from pydantic import ValidationError
from transformers.models.qwen3.modeling_qwen3 import Qwen3Config

from speculators.losses import resolve_loss_config
from speculators.models.dflash import DFlashSpeculatorConfig
from speculators.models.dflash.core import DFlashDraftModel
from speculators.models.dflash.dstill import (
    DStillOptions,
    anchor_priority,
    commit_counts,
    draft_to_verifier_ids,
    gather_log_softmax,
    greedy_refine,
    mask_count_weight,
    quality_weights,
    reveal_levels,
    root_probability,
    teacher_objective,
    topk_tail_kl,
    verifier_to_draft_ids,
)
from speculators.models.dflash.utils import select_anchors
from speculators.train.config import TrainConfig

# conditional_torch_compile compiles whenever CUDA exists, and inductor cannot
# lower flex/eager attention on every CPU platform, so run model steps on CUDA.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Keep the default fused KL on CUDA and exercise the same loss on CPU without Triton.
LOSS_CONFIG = None if DEVICE == "cuda" else resolve_loss_config("kl_div", "eager")

BLOCK = 4
VOCAB = 64
MASK_ID = 0


def _tiny_model(seed: int = 0) -> DFlashDraftModel:
    torch.manual_seed(seed)
    tl_config = Qwen3Config(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=VOCAB,
        _attn_implementation="eager",  # type: ignore[call-arg]
    )
    config = DFlashSpeculatorConfig(
        transformer_layer_config=tl_config,
        draft_vocab_size=VOCAB,
        block_size=BLOCK,
        aux_hidden_state_layer_ids=[0, 1],
        mask_token_id=MASK_ID,
        sample_from_anchor=False,
    )
    model = DFlashDraftModel(config)
    for module in (model.verifier_lm_head, model.lm_head, model.embed_tokens):
        torch.nn.init.normal_(module.weight)
    torch.nn.init.ones_(model.verifier_norm.weight)
    torch.nn.Module.to(model, DEVICE)
    return model


def _batch(seq_len: int = 32, two_docs: bool = False) -> dict:
    torch.manual_seed(1)
    half = seq_len // 2
    document_ids = torch.zeros(1, seq_len, dtype=torch.long)
    position_ids = torch.arange(seq_len).unsqueeze(0)
    sample_ids = torch.full((1, seq_len), 7, dtype=torch.long)
    if two_docs:
        document_ids[:, half:] = 1
        position_ids[:, half:] -= half
        sample_ids[:, half:] = 8
    batch = {
        "hidden_states": torch.randn(1, seq_len, 2 * 16),
        "input_ids": torch.randint(1, VOCAB, (1, seq_len)),
        "loss_mask": torch.ones(1, seq_len),
        "verifier_last_hidden_states": torch.randn(1, seq_len, 16),
        "document_ids": document_ids,
        "position_ids": position_ids,
        "sample_ids": sample_ids,
    }
    return {k: v.to(DEVICE) for k, v in batch.items()}


# ---------------------------------------------------------------------------
# Schedules
# ---------------------------------------------------------------------------


def test_commit_counts_match_paper_b16_k8():
    counts = commit_counts(16, 8)
    assert counts == [2, 2, 2, 2, 2, 2, 2, 1]
    assert sum(counts) == 15


@pytest.mark.parametrize(("block", "steps"), [(16, 8), (8, 3), (4, 8), (16, 1)])
def test_commit_counts_commit_every_future_position(block, steps):
    assert sum(commit_counts(block, steps)) == block - 1


def test_reveal_levels_match_paper_b16_k8():
    assert reveal_levels(16, 8) == pytest.approx([2 * i / 15 for i in range(8)])


def test_root_probability_schedule_endpoints_and_mean():
    kwargs = {"start": 0.5, "end": 0.85, "warmup": 0.1, "cooldown": 0.3}
    assert root_probability(0.0, **kwargs).item() == pytest.approx(0.5)
    assert root_probability(0.1, **kwargs).item() == pytest.approx(0.5)
    assert root_probability(0.7, **kwargs).item() == pytest.approx(0.85)
    assert root_probability(1.0, **kwargs).item() == pytest.approx(0.85)
    grid = torch.linspace(0, 1, 100_001)
    # Paper App. E: training-averaged root probability is approximately 0.71.
    assert root_probability(grid, **kwargs).mean().item() == pytest.approx(
        0.71, abs=1e-3
    )


def test_mask_count_weight_is_normalised_over_uniform_counts():
    counts = torch.arange(1, 16)
    assert torch.equal(mask_count_weight(counts, 16, 0.0), torch.ones(15))
    assert mask_count_weight(counts, 16, 1.5).mean().item() == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Anchors and vocabulary
# ---------------------------------------------------------------------------


def test_anchor_priority_is_deterministic_and_in_unit_interval():
    samples = torch.randint(0, 10_000, (1, 512))
    positions = torch.arange(512).unsqueeze(0)
    a = anchor_priority(samples, positions, seed=3)
    assert torch.equal(a, anchor_priority(samples, positions, seed=3))
    assert not torch.equal(a, anchor_priority(samples, positions, seed=4))
    assert a.min() >= 0
    assert a.max() < 1


def test_fixed_anchors_do_not_depend_on_packing_offset():
    """The same sample keeps its local anchors wherever it lands in a pack."""
    length, block = 20, 4
    alone = torch.ones(1, length)
    sample = torch.full((1, length), 5)
    pos = torch.arange(length).unsqueeze(0)
    anchors_alone, valid_alone = select_anchors(
        alone, 3, block, priority=anchor_priority(sample, pos, 0)
    )

    # Same sample packed after a 12-token prompt-only document.
    prefix = 12
    loss_mask = torch.cat([torch.zeros(1, prefix), alone], dim=1)
    samples = torch.cat([torch.full((1, prefix), 9), sample], dim=1)
    positions = torch.cat([torch.arange(prefix).unsqueeze(0), pos], dim=1)
    anchors_packed, valid_packed = select_anchors(
        loss_mask, 3, block, priority=anchor_priority(samples, positions, 0)
    )
    assert torch.equal(valid_alone, valid_packed)
    assert torch.equal(
        anchors_alone[valid_alone] + prefix, anchors_packed[valid_packed]
    )


def test_priority_anchors_pad_when_few_valid_positions():
    loss_mask = torch.zeros(1, 16)
    loss_mask[0, 3:6] = 1
    priority = torch.rand(1, 16)
    anchors, valid = select_anchors(loss_mask, 8, 4, priority=priority)
    assert valid.sum() == 3
    assert anchors[:3].tolist() == [3, 4, 5]
    assert torch.equal(anchors[3:], torch.zeros(5, dtype=torch.long))


def test_draft_vocab_round_trip():
    t2d = torch.zeros(10, dtype=torch.bool)
    t2d[[1, 4, 5, 8]] = True
    d2t = torch.tensor([1, 3, 3, 5])  # draft i -> verifier i + d2t[i]
    verifier = torch.tensor([1, 4, 5, 8, 2])
    draft, in_vocab = verifier_to_draft_ids(verifier, t2d)
    assert in_vocab.tolist() == [True, True, True, True, False]
    assert draft[:4].tolist() == [0, 1, 2, 3]
    assert draft_to_verifier_ids(draft[:4], d2t).tolist() == [1, 4, 5, 8]


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------


def test_gather_log_softmax_matches_autograd():
    torch.manual_seed(0)
    logits = torch.randn(2500, 37, dtype=torch.float64, requires_grad=True)
    ids = torch.randint(0, 37, (2500, 5))
    ids[:, 1] = ids[:, 0]  # repeated ids must accumulate gradient
    weights = torch.randn(2500, 5, dtype=torch.float64)

    ours = gather_log_softmax(logits, ids)
    (ours * weights).sum().backward()
    assert logits.grad is not None
    grad_ours = logits.grad.clone()

    logits.grad = None
    ref = torch.log_softmax(logits, -1).gather(1, ids)
    (ref * weights).sum().backward()
    torch.testing.assert_close(ours, ref.float(), atol=1e-5, rtol=0)
    torch.testing.assert_close(grad_ours, logits.grad, atol=1e-6, rtol=0)


def test_topk_tail_kl_equals_full_kl_when_k_covers_vocab():
    torch.manual_seed(0)
    t = torch.log_softmax(torch.randn(6, 9), -1)
    s = torch.log_softmax(torch.randn(6, 9), -1)
    full = (t.exp() * (t - s)).sum(-1)
    torch.testing.assert_close(topk_tail_kl(t, s), full, atol=1e-5, rtol=0)


def test_topk_tail_kl_coarsens_the_tail():
    torch.manual_seed(0)
    t = torch.log_softmax(torch.randn(4, 50), -1)
    s = torch.log_softmax(torch.randn(4, 50), -1)
    top = t.topk(5, -1).indices
    kd = topk_tail_kl(t.gather(1, top), s.gather(1, top))
    q_top, p_top = t.gather(1, top).exp(), s.gather(1, top).exp()
    q_o, p_o = 1 - q_top.sum(-1), 1 - p_top.sum(-1)
    expected = (q_top * (q_top / p_top).log()).sum(-1) + q_o * (q_o / p_o).log()
    torch.testing.assert_close(kd, expected, atol=1e-5, rtol=0)
    assert (kd >= -1e-6).all()


def test_quality_weights_follow_first_disagreement():
    endpoint = torch.tensor([[9, 1, 2, 3, 4, 5]])
    reference = torch.tensor([[9, 1, 7, 3, 4, 5]])
    scored = torch.tensor([[False, True, True, True, True, True]])
    w = quality_weights(endpoint, reference, scored, w_first=0.4, decay=0.5)
    torch.testing.assert_close(w, torch.tensor([[1.0, 1.0, 0.4, 0.2, 0.1, 0.05]]))
    flat = quality_weights(endpoint, reference, scored, w_first=0.4, decay=None)
    torch.testing.assert_close(flat, torch.tensor([[1.0, 1.0, 0.4, 0.4, 0.4, 0.4]]))
    agree = quality_weights(reference, reference, scored, 0.4, 0.5)
    assert torch.equal(agree, torch.ones_like(agree))


def test_teacher_objective_normalises_per_block_and_ignores_unscored_rows():
    model = _tiny_model()
    torch.manual_seed(0)
    logits = torch.randn(3, BLOCK, VOCAB, device=DEVICE)
    reference = torch.randint(1, VOCAB, (3, BLOCK), device=DEVICE)
    scored = torch.tensor(
        [[0, 1, 1, 1], [0, 0, 0, 1], [0, 0, 0, 0]], dtype=torch.bool, device=DEVICE
    )
    opts = DStillOptions(stage="teacher")
    loss, _ = teacher_objective(model, logits, reference, scored, opts)

    ce = -torch.log_softmax(logits, -1).gather(-1, reference[..., None])[..., 0]
    block0 = ce[0, 1:].mean()
    block1 = ce[1, 3]
    torch.testing.assert_close(loss, (block0 + block1) / 2, atol=1e-5, rtol=0)

    perturbed = logits.clone()
    perturbed[~scored] += 100 * torch.randn_like(perturbed[~scored])
    loss2, _ = teacher_objective(model, perturbed, reference, scored, opts)
    torch.testing.assert_close(loss, loss2)


# ---------------------------------------------------------------------------
# Rollout and stage steps
# ---------------------------------------------------------------------------


def _rollout(model: DFlashDraftModel, batch: dict, steps: int, topk: int = 4):
    ctx = model.prepare_context(
        batch["hidden_states"],
        batch["loss_mask"],
        batch["document_ids"],
        batch["position_ids"],
        6,
        anchor_priority(batch["sample_ids"], batch["position_ids"], 0),
    )
    anchors = batch["input_ids"][0, ctx["anchor_positions"]]
    fc = model.compute_fc(batch["hidden_states"])
    return greedy_refine(model, fc, ctx, anchors, steps, topk), anchors


@pytest.mark.parametrize("steps", [1, 2, 3])
def test_greedy_refine_commits_each_position_once(steps):
    model = _tiny_model().eval()
    traj, anchors = _rollout(model, _batch(), steps)
    kappa = traj.commit_pass
    assert torch.equal(kappa[:, 0], torch.zeros_like(kappa[:, 0]))
    assert kappa[:, 1:].min() >= 1
    assert kappa[:, 1:].max() <= steps
    for t, n_t in enumerate(commit_counts(BLOCK, steps), start=1):
        assert torch.equal((kappa == t).sum(-1), torch.full_like(kappa[:, 0], n_t))
    assert torch.equal(traj.endpoint_verifier[:, 0], anchors)
    # The committed token is the committing pass's argmax.
    assert torch.equal(traj.endpoint[:, 1:], traj.topk_ids[:, 1:, 0])


def test_greedy_refine_is_deterministic():
    model = _tiny_model().eval()
    batch = _batch()
    a, _ = _rollout(model, batch, 3)
    b, _ = _rollout(model, batch, 3)
    assert torch.equal(a.endpoint, b.endpoint)
    assert torch.equal(a.commit_pass, b.commit_pass)


def _forward(model, batch, opts, **extra):
    return model(
        **batch,
        max_anchors=6,
        dstill=opts,
        loss_config=LOSS_CONFIG,
        **extra,
    )


def test_teacher_stage_trains_and_reports_metrics():
    model = _tiny_model().train()
    opts = DStillOptions(stage="teacher", refine_steps=2)
    _, loss, metrics = _forward(model, _batch(two_docs=True), opts)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.fc.weight.grad is not None
    assert "full_acc_sum" in metrics
    assert "eal_sum" not in metrics  # meaningless with revealed holes


@pytest.mark.parametrize("next_doc", [1, -1])
def test_teacher_never_reveals_another_document_or_padding(monkeypatch, next_doc):
    model = _tiny_model().train()
    batch = _batch(two_docs=True)
    batch["document_ids"][:, 16:] = next_doc
    batch["loss_mask"].zero_()
    batch["loss_mask"][:, 14:16] = 1
    # Force every slot to be proposed for reveal at the document boundary.
    monkeypatch.setattr(
        "speculators.models.dflash.dstill.reveal_levels", lambda *_: [1.0]
    )
    blocks = []
    model.embed_tokens.register_forward_pre_hook(
        lambda _, args: blocks.append(args[0].view(-1, BLOCK))
    )
    _forward(model, batch, DStillOptions(stage="teacher"))
    first = blocks[0][0]
    assert torch.equal(first[:2], batch["input_ids"][0, 14:16])
    assert (first[2:] == MASK_ID).all()


def test_student_stage_keeps_teacher_frozen_and_out_of_the_module_tree():
    student = _tiny_model().train()
    teacher = copy.deepcopy(student)
    teacher_weights = {k: v.clone() for k, v in teacher.state_dict().items()}
    student.attach_dstill_teacher(teacher)

    assert student.accepts_training_progress
    assert not any(k.startswith("dstill_teacher") for k in student.state_dict())
    student_params = {id(p) for p in student.parameters()}
    assert not any(id(p) in student_params for p in teacher.parameters())

    opts = DStillOptions(stage="student", refine_steps=2, kd_topk=4)
    _, loss, metrics = _forward(
        student,
        _batch(two_docs=True),
        opts,
        training_progress=torch.tensor(0.3, device=DEVICE),
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None for p in teacher.parameters())
    assert student.fc.weight.grad is not None
    for k, v in teacher.state_dict().items():
        torch.testing.assert_close(v, teacher_weights[k].to(v.device))
    assert {"ce_loss_sum", "kd_loss_sum", "root_frac_sum"} <= metrics.keys()


def test_student_rejects_mismatched_teacher():
    student = _tiny_model()
    teacher = copy.deepcopy(student)
    teacher.config.block_size = BLOCK * 2
    with pytest.raises(ValueError, match="block_size"):
        student.attach_dstill_teacher(teacher)


def test_eval_stage_reports_one_pass_and_refined_accepted_length():
    model = _tiny_model().eval()
    opts = DStillOptions(stage="eval", refine_steps=2, eval_refine=True)
    with torch.no_grad():
        _, loss, metrics = _forward(model, _batch(), opts)
    assert torch.isfinite(loss)
    assert {"eal_sum", "eal_total", "refine2_eal_sum", "refine2_eal_total"} <= (
        metrics.keys()
    )
    assert metrics["refine2_eal_sum"] / metrics["refine2_eal_total"] >= 1.0
    for name in ("root", "refine2", "verifier"):
        assert metrics[f"{name}_token_histogram"].sum() == metrics["full_acc_total"]
    assert metrics["refine2_position_1_acc_total"] == metrics["position_1_acc_total"]


def test_one_pass_teacher_rollout_equals_root_prediction():
    """K=1 commits every position from the root, i.e. plain one-pass drafting."""
    model = _tiny_model().eval()
    batch = _batch()
    with torch.no_grad():
        traj, _ = _rollout(model, batch, 1)
        ctx = model.prepare_context(
            batch["hidden_states"],
            batch["loss_mask"],
            batch["document_ids"],
            batch["position_ids"],
            6,
            anchor_priority(batch["sample_ids"], batch["position_ids"], 0),
        )
        _, logits = model.draft_logits(
            model.compute_fc(batch["hidden_states"]),
            model.anchor_block_token_ids(batch["input_ids"], ctx),
            ctx,
        )
    root = logits.argmax(-1).view(-1, BLOCK)
    assert torch.equal(traj.endpoint[:, 1:], root[:, 1:])


def test_default_forward_unchanged_by_refactor():
    """The DStill-free path still returns the original DFlash triple."""
    model = _tiny_model().eval()
    batch = _batch()
    batch.pop("sample_ids")
    torch.manual_seed(0)
    with torch.no_grad():
        _, loss, metrics = model(**batch, max_anchors=6, loss_config=LOSS_CONFIG)
    assert torch.isfinite(loss)
    assert "eal_sum" in metrics


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def _cfg(**dstill) -> TrainConfig:
    return TrainConfig.model_validate(
        {
            "speculator_type": "dflash",
            "generation": {"on_missing": "raise"},
            "dstill": dstill,
        }
    )


def test_config_teacher_stage_flattens_options():
    flat = _cfg(dstill_stage="teacher").flatten()
    assert flat["dstill_stage"] == "teacher"
    train, val = DFlashDraftModel.get_trainer_kwargs(**flat)
    assert train["dstill"].stage == "teacher"
    assert train["dstill"].anchor_seed == flat["seed"]
    assert val["dstill"].stage == "eval"
    assert val["dstill"].eval_refine


def test_config_student_defaults_init_to_teacher():
    cfg = _cfg(dstill_stage="student", dstill_teacher_path="/ckpt/teacher")
    assert cfg.draft.from_pretrained == "/ckpt/teacher"
    _, val = DFlashDraftModel.get_trainer_kwargs(**cfg.flatten())
    assert not val["dstill"].eval_refine


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"speculator_type": "dspark"}, "speculator-type dflash"),
        ({"dflash": {"sample_from_anchor": True}}, "sample_from_anchor"),
    ],
)
def test_config_rejects_unsupported_dstill_setups(kwargs, match):
    base = {
        "speculator_type": "dflash",
        "generation": {"on_missing": "raise"},
        "dstill": {"dstill_stage": "teacher"},
    }
    base.update(kwargs)
    with pytest.raises(ValidationError, match=match):
        TrainConfig.model_validate(base)


def test_config_student_requires_teacher():
    with pytest.raises(ValidationError, match="dstill-teacher-path"):
        _cfg(dstill_stage="student")


def test_config_default_has_dstill_off():
    flat = TrainConfig(speculator_type="dflash").flatten()
    assert flat["dstill_stage"] == "none"
    train, _ = DFlashDraftModel.get_trainer_kwargs(**flat)
    assert "dstill" not in train
    assert math.isclose(flat["dstill_kd_alpha"], 0.2)


def _draft_vocab_model() -> DFlashDraftModel:
    """Tiny model whose draft vocab keeps every 4th verifier token."""
    torch.manual_seed(0)
    tl_config = Qwen3Config(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=VOCAB,
        _attn_implementation="eager",  # type: ignore[call-arg]
    )
    config = DFlashSpeculatorConfig(
        transformer_layer_config=tl_config,
        draft_vocab_size=VOCAB // 4,
        block_size=BLOCK,
        aux_hidden_state_layer_ids=[0, 1],
        mask_token_id=MASK_ID,
        sample_from_anchor=False,
    )
    model = DFlashDraftModel(config)
    kept = torch.arange(0, VOCAB, 4)
    t2d = torch.zeros(VOCAB, dtype=torch.bool)
    t2d[kept] = True
    d2t = kept - torch.arange(VOCAB // 4)
    model.load_vocab_mappings(t2d, d2t)
    for module in (model.verifier_lm_head, model.lm_head, model.embed_tokens):
        torch.nn.init.normal_(module.weight)
    torch.nn.init.ones_(model.verifier_norm.weight)
    torch.nn.Module.to(model, DEVICE)
    return model


def test_rollout_feeds_back_verifier_ids_with_a_draft_vocab():
    model = _draft_vocab_model().eval()
    traj, _ = _rollout(model, _batch(), 2)
    assert traj.endpoint.max() < VOCAB // 4
    expected = traj.endpoint[:, 1:] + model.d2t[traj.endpoint[:, 1:]]
    assert torch.equal(traj.endpoint_verifier[:, 1:], expected)
    assert model.t2d[traj.endpoint_verifier[:, 1:]].all()


def test_stages_run_with_a_draft_vocab():
    teacher = _draft_vocab_model().train()
    opts = DStillOptions(stage="teacher", refine_steps=2)
    _, loss, _ = _forward(teacher, _batch(), opts)
    assert torch.isfinite(loss)

    student = copy.deepcopy(teacher)
    student.attach_dstill_teacher(teacher.eval())
    _, loss, _ = _forward(
        student,
        _batch(),
        DStillOptions(stage="student", refine_steps=2, kd_topk=4),
        training_progress=torch.tensor(0.5, device=DEVICE),
    )
    assert torch.isfinite(loss)
    loss.backward()
