"""DStill uses one global denominator per optimizer update."""

import json
from unittest.mock import Mock

import pytest
import torch

from speculators.train import trainer
from speculators.train.trainer import Trainer, TrainerConfig, _dstill_global_loss


def test_uneven_ranks_match_global_gradient(monkeypatch):
    # Simulate DDP averaging the scaled gradients of means over 1 and 3 blocks.
    monkeypatch.setattr(trainer.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(
        trainer.dist, "all_reduce", lambda x: x.copy_(torch.tensor([4.0, 0.0]))
    )
    x = torch.tensor(1.0, requires_grad=True)
    for count, value in [(1, 2), (3, 6)]:
        scaled, update = _dstill_global_loss(
            x * value, torch.tensor(count), distributed=True
        )
        assert update
        (scaled / 2).backward()
    assert x.grad is not None
    assert x.grad.item() == pytest.approx((2 + 3 * 6) / 4)


def test_empty_rank_still_participates(monkeypatch):
    monkeypatch.setattr(trainer.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(
        trainer.dist, "all_reduce", lambda x: x.copy_(torch.tensor([1.0, 0.0]))
    )
    loss, update = _dstill_global_loss(
        torch.tensor(0.0), torch.tensor(0), distributed=True
    )
    assert update
    assert loss.item() == 0


def test_empty_step_and_nonfinite_loss():
    obj = Trainer.__new__(Trainer)
    obj.is_distributed = False
    param = torch.nn.Parameter(torch.ones(()))
    opt = torch.optim.AdamW([param], lr=0.1)
    obj.optimizers = [opt]
    kwargs = {"dstill": object()}
    assert not obj._backward(param * 0, {"loss_total": torch.tensor(0)}, kwargs)
    assert param.grad is not None
    assert param.grad.item() == 0
    with pytest.raises(FloatingPointError):
        obj._backward(param * float("nan"), {"loss_total": torch.tensor(1)}, kwargs)


def test_validation_record_follows_success(tmp_path):
    obj = Trainer.__new__(Trainer)
    obj.rank = 0
    obj.global_step = 42
    obj.checkpointer = Mock(path=tmp_path)
    epoch = tmp_path / "0"
    epoch.mkdir()
    (epoch / "training_state.json").write_text("{}")
    with pytest.raises(FloatingPointError):
        obj._record_dstill_validation(0, {"loss_epoch": float("nan")})
    assert not (epoch / "validation.json").exists()
    obj._record_dstill_validation(0, {"loss_epoch": 1.0})
    assert json.loads((epoch / "validation.json").read_text()) == {
        "epoch": 0,
        "global_step": 42,
        "metrics": {"loss_epoch": 1.0},
    }


def test_progress_uses_unsliced_epoch(monkeypatch):
    obj = Trainer.__new__(Trainer)
    obj.config = TrainerConfig(lr=1e-4, num_epochs=2, save_path="x")
    obj.train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.arange(10))
    )
    obj._passes_training_progress = True
    monkeypatch.setattr(obj, "local_rank", "cpu", raising=False)
    obj.global_step = 4
    obj._prepare_resume_skip(0)
    obj.train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.arange(6))
    )
    assert obj._training_progress().item() == pytest.approx(0.2)
