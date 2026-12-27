"""Training-side plumbing for DStill: sample ids, progress, teacher provenance."""

from pathlib import Path
from typing import Any, cast

import pytest
import torch
from datasets import Dataset

from speculators.provenance import save_checkpoint_provenance, sha256_file
from speculators.train.checkpointer import SingleGPUCheckpointer
from speculators.train.data import ArrowDataset, SpeculatorsDataset
from speculators.train.hidden_states_source import OfflineHiddenStatesSource
from speculators.train.trainer import Trainer, TrainerConfig, _validation_diversity


class _CachedTransfer:
    def __init__(self, samples: dict[int, dict[str, torch.Tensor]]):
        self.samples = samples

    def get_cached(self, idx: int):
        return self.samples.get(idx)


def _dataset(tmp_path: Path, include_sample_ids: bool) -> SpeculatorsDataset:
    Dataset.from_dict(
        {
            "input_ids": [[1, 2, 3], [4, 5]],
            "loss_mask": [[1, 1, 1], [1, 1]],
            "seq_len": [3, 2],
        }
    ).save_to_disk(str(tmp_path / "data"))
    records = ArrowDataset(datapath=str(tmp_path / "data"))
    records.data.set_format(type="torch")
    transfer = _CachedTransfer(
        {
            0: {
                "hidden_states": torch.randn(3, 2, 4),
                "token_ids": torch.tensor([1, 2, 3]),
            },
            1: {
                "hidden_states": torch.randn(2, 2, 4),
                "token_ids": torch.tensor([4, 5]),
            },
        }
    )
    return SpeculatorsDataset(
        records=records,
        max_len=8,
        hidden_states=OfflineHiddenStatesSource(
            transfer=transfer,  # type: ignore[arg-type]
            on_missing="raise",
        ),
        hidden_size=4,
        num_target_layers=1,
        include_sample_ids=include_sample_ids,
    )


def test_batches_carry_per_position_sample_ids_when_requested(tmp_path):
    batch = _dataset(tmp_path, include_sample_ids=True).__getitems__([1, 0])
    assert batch["sample_ids"].tolist() == [[1, 1, 0, 0, 0, 0, 0, 0]]
    # Per-document positions restart, so (sample, position) is packing-invariant.
    assert batch["position_ids"].tolist() == [[0, 1, 0, 1, 2, 0, 0, 0]]


def test_batches_omit_sample_ids_by_default(tmp_path):
    batch = _dataset(tmp_path, include_sample_ids=False).__getitems__([0])
    assert "sample_ids" not in batch


@pytest.mark.parametrize(
    ("global_step", "expected"), [(0, 0.0), (5, 0.25), (20, 1.0), (40, 1.0)]
)
def test_training_progress_follows_the_schedule_horizon(global_step, expected):
    trainer = Trainer.__new__(Trainer)
    trainer.config = TrainerConfig(lr=1e-4, num_epochs=2, save_path="x")
    trainer.train_loader = cast("Any", list(range(10)))  # 2 epochs x 10 = 20
    trainer.global_step = global_step
    trainer.local_rank = cast("Any", "cpu")
    assert trainer._training_progress().item() == pytest.approx(expected)


def test_training_progress_respects_max_steps():
    trainer = Trainer.__new__(Trainer)
    trainer.config = TrainerConfig(lr=1e-4, num_epochs=5, save_path="x", max_steps=8)
    trainer.train_loader = cast("Any", list(range(10)))
    trainer.global_step = 2
    trainer.local_rank = cast("Any", "cpu")
    assert trainer._training_progress().item() == pytest.approx(0.25)


def _fake_teacher(tmp_path: Path) -> Path:
    teacher = tmp_path / "teacher"
    teacher.mkdir()
    (teacher / "model.safetensors").write_bytes(b"weights")
    (teacher / "train_command.txt").write_text(
        "speculators train --dstill-stage teacher\n"
    )
    return teacher


def test_teacher_provenance_records_hash_and_train_command(tmp_path):
    teacher = _fake_teacher(tmp_path)
    out = tmp_path / "student"
    written = save_checkpoint_provenance(out, str(teacher), prefix="teacher")
    assert [p.name for p in written] == [
        "teacher_checkpoint_sha256.txt",
        "teacher_train_command.txt",
    ]
    digest = sha256_file(teacher / "model.safetensors")
    assert f"{digest}  model.safetensors" in (out / written[0].name).read_text()
    assert "--dstill-stage teacher" in (out / written[1].name).read_text()


def test_checkpoints_carry_teacher_provenance(tmp_path):
    save_checkpoint_provenance(tmp_path, str(_fake_teacher(tmp_path)), prefix="teacher")
    (tmp_path / "0").mkdir()
    SingleGPUCheckpointer(str(tmp_path))._copy_train_command(0)
    assert (tmp_path / "0" / "teacher_checkpoint_sha256.txt").is_file()
    assert (tmp_path / "0" / "teacher_train_command.txt").is_file()


def test_anchor_id_base_preserves_storage_lookup(tmp_path):
    dataset = _dataset(tmp_path, include_sample_ids=True)
    dataset.sample_id_base = 5000
    batch = dataset.__getitems__([1, 0])
    assert batch["sample_ids"].tolist() == [[5001, 5001, 5000, 5000, 5000, 0, 0, 0]]


def test_validation_diversity_counts_union_across_ranks(monkeypatch):

    metrics = {
        "root_token_histogram": torch.tensor([2.0, 1.0, 0.0]),
        "loss_sum": torch.tensor(1.0),
    }
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda x: x.add_(torch.tensor([0.0, 2.0, 1.0]))
    )
    assert _validation_diversity(metrics, distributed=True) == {
        "root_unique_tokens": 3,
        "root_top_token_share": 0.5,
    }
    assert list(metrics) == ["loss_sum"]
