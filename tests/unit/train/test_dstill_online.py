"""Online DStill training uses the same verifier inputs at both stages."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from datasets import Dataset
from safetensors.torch import save_file

from hs_connectors import FileTransfer
from speculators.train import cli, dataloader, hidden_states_source
from speculators.train.config import TrainConfig
from speculators.train.data import SpeculatorsDataset

TAPS = [1, 6, 11, 17, 22, 27]


def _config(stage, *extra):
    return TrainConfig.resolve(
        [
            "--verifier-name-or-path",
            "verifier",
            "--on-missing",
            "generate",
            "--speculator-type",
            "dflash",
            "--target-layer-ids",
            *map(str, TAPS),
            "--dstill-stage",
            stage,
            *(["--dstill-teacher-path", "teacher"] if stage == "student" else []),
            *extra,
        ]
    )


def test_online_dstill_capture_layout(monkeypatch):
    monkeypatch.setattr(
        cli,
        "get_verifier_config",
        lambda *a, **kw: SimpleNamespace(num_hidden_layers=27),
    )
    cfg = _config("student")
    assert cfg.generation.max_inflight_generations == 4
    assert cli._dstill_capture_layers(cfg, TAPS) == 6
    with pytest.raises(ValueError, match="target-layer-ids"):
        cli._dstill_capture_layers(cfg, [1, 2, 3])


@pytest.mark.parametrize("stage", ["teacher", "student"])
def test_online_dstill_loaders(tmp_path, monkeypatch, stage):
    cfg = _config(stage, "--max-inflight-generations", "1")
    monkeypatch.setattr(
        cli,
        "get_verifier_config",
        lambda *a, **kw: SimpleNamespace(num_hidden_layers=30),
    )
    data = Dataset.from_dict(
        {
            "input_ids": [[1, 2, n] for n in range(4)],
            "loss_mask": [[0, 1, 1]] * 4,
            "seq_len": [3] * 4,
        }
    )
    data.set_format(type="torch")
    data.save_to_disk(str(tmp_path / "data"))
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    validate = Mock()
    monkeypatch.setattr(dataloader, "validate_vllm_model", validate)
    calls = []

    async def generate(_client, model, item, **_kwargs):
        # Limit 1 holds through transfer and cleanup, including the retry.
        calls.append((model, item["input_ids"], list(scratch.iterdir())))
        # First capture omits the verifier final layer. A bad transfer should
        # be deleted and retried before it can become a validation target.
        layers = 6 if len(calls) == 1 else 7
        states = torch.arange(layers).view(1, -1, 1).expand(3, layers, 4)
        path = str(scratch / f"{len(calls)}.safetensors")
        save_file(
            {
                "token_ids": torch.tensor(item["input_ids"]),
                "hidden_states": states.contiguous(),
            },
            path,
        )
        return path, {"hidden_states_path": path}

    monkeypatch.setattr(hidden_states_source, "generate_hidden_states_async", generate)
    train, val = dataloader.create_train_val_loaders(
        data_path=str(tmp_path / "data"),
        total_seq_len=6,
        hidden_states_dtype=torch.bfloat16,
        transfer=FileTransfer(scratch),
        vllm_endpoint=cfg.generation.vllm_endpoint,
        on_missing=cfg.generation.on_missing,
        verifier_name_or_path=cfg.verifier.verifier_name_or_path,
        request_timeout=1,
        max_retries=0,
        generation_validation_retries=1,
        max_consecutive_generation_failures=1,
        hidden_size=4,
        num_target_layers=len(TAPS),
        expected_capture_layers=cli._dstill_capture_layers(cfg, TAPS),
        num_workers=0,
        prefetch_factor=1,
        max_inflight_generations=cfg.generation.max_inflight_generations,
        preprocess=None,
        train_data_ratio=0.5,
        include_sample_ids=cfg.dstill.dstill_fixed_anchors,
    )
    validate.assert_called_once_with(cfg.generation.vllm_endpoint, "verifier")
    try:
        for loader, indices in ((train, [0, 1]), (val, [2, 3]), (train, [0, 1])):
            assert isinstance(loader.dataset, SpeculatorsDataset)
            batch = loader.dataset.__getitems__([0, 1])
            assert batch["error_records"] == 0
            assert batch["sample_ids"].tolist() == [
                [n for n in indices for _ in range(3)]
            ]
            assert batch["document_ids"].tolist() == [[0, 0, 0, 1, 1, 1]]
            assert batch["loss_mask"].tolist() == [[0, 1, 1] * 2]
            assert batch["hidden_states"].shape == (1, 6, 24)
            assert batch["hidden_states"][0, 0, ::4].tolist() == list(range(6))
            assert (batch["verifier_last_hidden_states"] == 6).all()
            assert not list(scratch.iterdir())
    finally:
        assert isinstance(train.dataset, SpeculatorsDataset)
        train.dataset.close()
    assert calls == [("verifier", [1, 2, n], []) for n in [0, 0, 1, 2, 3, 0, 1]]
