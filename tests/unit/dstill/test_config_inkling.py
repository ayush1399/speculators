"""Inkling uses execution visits for extraction and physical layers for weights."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import pytest
import torch
from transformers import Qwen3Config

from speculators.models.dflash import DFlashSpeculatorConfig
from speculators.models.dflash.core import DFlashDraftModel
from speculators.models.dflash.model_definitions import Qwen3DFlashAttention
from speculators.models.utils import (
    get_verifier_config,
    resolve_target_layer_ids,
)
from speculators.train import cli
from speculators.train.config import TrainConfig

ROOT = Path(__file__).resolve().parents[3]
TAPS = [5, 23, 41, 48]


@pytest.fixture
def inkling(tmp_path):
    pytest.importorskip("transformers.models.inkling2_loop")
    config = {
        "model_type": "inkling2_loop",
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "vocab_size": 201024,
            "unpadded_vocab_size": 200058,
            "loop_config": {
                "core_start": 6,
                "core_end": 18,
                "num_passes": 3,
                "gate_rank": 64,
                "is_varloop": False,
            },
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    return str(tmp_path)


def recipe(model, stage):
    args = subprocess.run(  # noqa: S603
        [
            "/bin/bash",
            "-euc",
            (
                'source scripts/dstill/inkling-2-mini.sh; inkling_args "$1"; '
                'printf "%s\\0" "${DSTILL_ARGS[@]}"'
            ),
            "test",
            stage,
        ],
        cwd=ROOT,
        env={"PATH": os.environ["PATH"], "TEACHER_CHECKPOINT": "teacher/4"},
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\0")[:-1]
    return TrainConfig.resolve(
        ["--verifier-name-or-path", model, "--on-missing", "generate", *args]
    )


def test_inkling_teacher(inkling, monkeypatch):
    config = get_verifier_config(inkling)
    assert config.total_num_hidden_layers == 48
    assert config.num_hidden_layers == 24
    with pytest.raises(ValueError, match="target_layer_ids must be distinct"):
        resolve_target_layer_ids([5, 49], inkling)
    cfg = recipe(inkling, "teacher")
    args = argparse.Namespace(**cfg.flatten())
    assert args.epochs == 5
    monkeypatch.setattr(DFlashDraftModel, "load_verifier_weights", lambda _: None)
    d2t, t2d, size = cli.parse_vocab_mappings(args)
    assert size == 201024
    with torch.device("meta"):
        model = cli.build_draft_model(args, DFlashDraftModel, t2d, d2t, size)
    assert isinstance(model, DFlashDraftModel)
    assert model.target_layer_ids == TAPS
    assert cli._dstill_capture_layers(cfg, TAPS) == 4
    assert model.config.mask_token_id == 200058
    assert model.block_size == 16
    assert isinstance(model.verifier_norm, torch.nn.Identity)
    assert model.config.transformer_layer_config.unpadded_vocab_size == 200058
    assert model.config.transformer_layer_config.verifier_logit_softcap == 30.0
    assert model.config.transformer_layer_config.is_causal is False
    assert isinstance(model.backbone.fc, torch.nn.Linear)
    assert model.backbone.fc.in_features == 4 * 2304
    assert isinstance(model.layers, torch.nn.ModuleList)
    assert len(model.layers) == 3
    for layer, window in zip(model.layers, [1024, None, 1024], strict=True):
        assert isinstance(layer.self_attn, Qwen3DFlashAttention)
        assert layer.self_attn.sliding_window == window


def test_inkling_student(inkling):
    cfg = recipe(inkling, "student")
    assert cfg.draft.from_pretrained == cfg.dstill.dstill_teacher_path == "teacher/4"
    assert cfg.trainer.epochs == 3
    assert cfg.dstill.dstill_refine_steps == 8
    assert cli._dstill_capture_layers(cfg, TAPS) == 4


@pytest.mark.parametrize("taps", [TAPS, TAPS[:-1]])
def test_inkling_extractor_appends_final_visit_once(monkeypatch, inkling, taps):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from scripts.launch_vllm import _build_train_cmd  # noqa: PLC0415

    args = argparse.Namespace(
        model=inkling,
        trust_remote_code=False,
        hidden_states_backend="file",
        hidden_states_path=inkling,
        include_last_layer=True,
        target_layer_ids=taps.copy(),
    )
    with pytest.warns(UserWarning, match="custom target layer"):
        cmd = _build_train_cmd(args, [])
    spec = json.loads(cmd[cmd.index("--speculative_config") + 1])
    assert (
        spec["draft_model_config"]["hf_config"]["eagle_aux_hidden_state_layer_ids"]
        == TAPS
    )
    assert args.target_layer_ids == taps


def test_inkling_output_excludes_padding_and_softcaps_targets():
    # The spare input embedding can be a mask, never a predicted token.
    decoder = Qwen3Config(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=32,
    )
    decoder._attn_implementation = "eager"
    decoder.unpadded_vocab_size = 29
    decoder.verifier_logit_softcap = 30.0
    model = DFlashDraftModel(
        DFlashSpeculatorConfig(
            transformer_layer_config=decoder,
            draft_vocab_size=32,
            block_size=4,
            aux_hidden_state_layer_ids=TAPS,
            mask_token_id=29,
            sample_from_anchor=False,
        )
    )
    model.verifier_norm = torch.nn.Identity()
    for module in (model.lm_head, model.verifier_lm_head, model.embed_tokens):
        torch.nn.init.normal_(module.weight)
    states = torch.randn(1, 12, 64)
    ctx = model.prepare_context(
        states,
        torch.ones(1, 12),
        torch.zeros(1, 12, dtype=torch.long),
        torch.arange(12).unsqueeze(0),
        2,
    )
    root = model.anchor_block_token_ids(torch.ones(1, 12, dtype=torch.long), ctx)
    hidden, logits = model.draft_logits(model.compute_fc(states), root, ctx)
    torch.testing.assert_close(logits, model.lm_head(hidden)[..., :29])
    final = states[..., -16:] * 20
    raw = model.verifier_lm_head(final[:, ctx["anchored_block_indices"] - 1])[..., :29]
    torch.testing.assert_close(
        model.compute_targets(final, ctx), 30 * torch.tanh(raw / 30)
    )
