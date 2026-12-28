"""Exercise the actual Bash recipe, training CLI and DFlash parameter shapes."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import pytest
import torch

from speculators.models.dflash.core import DFlashDraftModel
from speculators.models.dflash.model_definitions import Qwen3DFlashAttention
from speculators.train.cli import build_draft_model, parse_vocab_mappings
from speculators.train.config import TrainConfig

RECIPE = Path(__file__).resolve().parents[3] / "scripts/dstill/gemma4.sh"


def recipe(stage, **options):
    return subprocess.run(  # noqa: S603
        [
            "/bin/bash",
            "-euc",
            'source "$1"; gemma4_args "$2"; printf "%s\\0" "${DSTILL_ARGS[@]}"',
            "test",
            str(RECIPE),
            stage,
        ],
        env={"PATH": os.environ["PATH"], **options},
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\0")[:-1]


def resolve(model, stage, **options):
    return TrainConfig.resolve(
        [
            "--verifier-name-or-path",
            str(model),
            "--on-missing",
            "generate",
            *recipe(stage, **options),
        ]
    )


def test_teacher_architecture(tmp_path, monkeypatch):
    # An offline config suffices. Build the whole draft on meta to count
    # trainable parameters without loading the verifier or allocating its heads.
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "gemma4",
                "architectures": ["Gemma4ForConditionalGeneration"],
                "text_config": {
                    "model_type": "gemma4_text",
                    "hidden_size": 2816,
                    "num_hidden_layers": 30,
                    "vocab_size": 262144,
                },
            }
        )
    )
    cfg = resolve(tmp_path, "teacher")
    args = argparse.Namespace(**cfg.flatten())
    assert args.dstill_refine_steps == 8
    assert args.dstill_mask_count_alpha == 0
    assert args.dstill_position_decay_gamma is None
    assert args.draft_vocab_size is None
    assert args.checkpoint_freq == 1
    assert args.epochs == 1
    assert args.causal_attention is False
    assert args.scheduler_total_steps is None
    assert args.target_layer_ids == [1, 6, 11, 17, 22, 27]
    monkeypatch.setattr(DFlashDraftModel, "load_verifier_weights", lambda _: None)
    d2t, t2d, size = parse_vocab_mappings(args)
    assert d2t is None
    assert t2d is None
    assert size == 262144
    with torch.device("meta"):
        model = build_draft_model(args, DFlashDraftModel, t2d, d2t, size)
    assert isinstance(model, DFlashDraftModel)
    assert model.config.transformer_layer_config.is_causal is False
    assert model.config.mask_token_id == 4
    assert model.block_size == 16
    assert model.target_layer_ids == args.target_layer_ids
    assert isinstance(model.layers, torch.nn.ModuleList)
    assert isinstance(model.backbone.fc, torch.nn.Linear)
    assert isinstance(model.embed_tokens, torch.nn.Embedding)
    assert len(model.layers) == 5
    for layer in model.layers:
        assert isinstance(layer.self_attn, Qwen3DFlashAttention)
        assert layer.self_attn.sliding_window == 2048
    assert model.backbone.fc.in_features == 6 * 2816
    assert not model.use_draft_vocab
    assert not model.lm_head.weight.requires_grad
    assert not model.embed_tokens.weight.requires_grad
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 429_689_088
    checkpoint = tmp_path / "teacher"
    model.config.save_pretrained(checkpoint)
    saved = DFlashDraftModel.config_class.from_pretrained(checkpoint)
    assert saved.transformer_layer_config.is_causal is False
    assert saved.transformer_layer_config.layer_types == ["sliding_attention"] * 5
    assert saved.transformer_layer_config.sliding_window == 2048
    assert saved.draft_vocab_size == 262144
    assert saved.aux_hidden_state_layer_ids == args.target_layer_ids


def test_student_objective(tmp_path):
    path = str(tmp_path / "teacher checkpoint")
    cfg = resolve(tmp_path, "student", TEACHER_CHECKPOINT=path)
    assert cfg.draft.from_pretrained == cfg.dstill.dstill_teacher_path == path
    assert not cfg.draft.draft_config
    assert cfg.trainer.epochs == 3
    assert cfg.dstill.dstill_fixed_anchors
    assert cfg.dstill.dstill_refine_steps == 8
    assert cfg.dstill.dstill_kd_topk == 16
    assert cfg.dstill.dstill_kd_alpha == 0.2
    assert cfg.dstill.dstill_p_root_start == 0.5
    assert cfg.dstill.dstill_p_root_end == 0.85
    assert cfg.dstill.dstill_p_root_warmup == 0.1
    assert cfg.dstill.dstill_p_root_cooldown == 0.3
    assert cfg.dstill.dstill_quality_weight_first is None
    assert cfg.dstill.dstill_quality_weight_decay is None


@pytest.mark.parametrize("stage", ["teacher", "student"])
def test_schedule_overrides(tmp_path, stage):
    cfg = resolve(
        tmp_path,
        stage,
        STUDENT_EPOCHS="1",
        TEACHER_EPOCHS="2",
        TEACHER_CHECKPOINT="teacher",
        SCHEDULER_TOTAL_STEPS="1234",
        TOTAL_SEQ_LEN="16384",
        MAX_ANCHORS="256",
        LR="1e-4",
    )
    assert cfg.trainer.epochs == (2 if stage == "teacher" else 1)
    assert cfg.scheduler.scheduler_total_steps == 1234
    assert cfg.data.total_seq_len == 16384
    assert cfg.data.max_anchors == 256
    assert cfg.optimizer.lr == 1e-4


def test_rejects_missing_teacher_and_invalid_horizon():
    with pytest.raises(subprocess.CalledProcessError):
        recipe("student")
    with pytest.raises(subprocess.CalledProcessError):
        recipe("teacher", SCHEDULER_TOTAL_STEPS="0")


@pytest.mark.parametrize("validated", [False, True])
@pytest.mark.parametrize("example", ["gemma4_26b", "inkling_2_mini"])
def test_online_example_handoff(tmp_path, validated, example):
    root = RECIPE.parents[2]
    output = tmp_path / "run"
    # Replace the GPU commands with shell functions and parse the real argv.
    result = subprocess.run(
        [
            "/bin/bash",
            "-c",
            r"""
            curl() { [[ $1 == -fs ]]; }
            python() { exec sleep 60; }
            torchrun() {
                shift 5  # --standalone --nproc-per-node N -m speculators.train
                printf '%s\0' "$@" >> "$OUTPUT_DIR/args"
                if [[ $VALIDATED == yes ]]; then
                    mkdir -p "$OUTPUT_DIR/teacher/4"
                    echo '{}' > "$OUTPUT_DIR/teacher/4/validation.json"
                fi
            }
            source "examples/train/dstill_${EXAMPLE}_online.sh"
            """,
        ],
        cwd=root,
        env={
            "PATH": os.environ["PATH"],
            "MODEL": str(tmp_path),
            "DATA_PATH": str(tmp_path),
            "OUTPUT_DIR": str(output),
            "VALIDATED": "yes" if validated else "no",
            "EXAMPLE": example,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    args = (output / "args").read_bytes().decode().split("\0")[:-1]
    if not validated:
        assert result.returncode != 0
        assert "Missing validation metrics" in result.stderr
        assert args.count("--dstill-stage") == 1
        return
    assert result.returncode == 0, result.stderr
    split = args.index("--speculator-type", 1)
    teacher = TrainConfig.resolve(args[:split])
    student = TrainConfig.resolve(args[split:])
    assert teacher.draft.target_layer_ids == student.draft.target_layer_ids
    if example == "inkling_2_mini":
        assert teacher.draft.target_layer_ids == [5, 23, 41, 48]
    assert teacher.trainer.epochs == 5
    assert student.dstill.dstill_teacher_path == str(output / "teacher/4")
