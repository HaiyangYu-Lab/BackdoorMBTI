from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import TensorDataset


class _FeatureToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(2, 2, bias=False)

    def forward(self, inputs):
        features = torch.stack([inputs[:, 0, 0, 0], inputs[:, 0, 0, 1]], dim=1)
        return self.fc(features)


def _tbt_args(**overrides):
    values = {
        "attack_target": 1,
        "input_height": 2,
        "input_width": 2,
        "num_classes": 2,
        "tbt_trigger_start": 0,
        "tbt_trigger_end": 1,
        "tbt_trigger_value": 1.0,
        "tbt_tamper_layer": "fc.weight",
        "tbt_tamper_indices": [],
        "tbt_search_topk": 1,
        "tbt_search_batches": 1,
        "tbt_enable_quantization": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _loader():
    inputs = torch.zeros(4, 1, 2, 2)
    inputs[:, 0, 0, 0] = 1.0
    inputs[:, 0, 0, 1] = 5.0
    labels = torch.zeros(4, dtype=torch.long)
    return torch.utils.data.DataLoader(TensorDataset(inputs, labels), batch_size=2)


def test_image_attack_package_no_longer_exposes_tbt():
    import attacks.image as image_attacks

    with pytest.raises(AttributeError):
        image_attacks.TBT


def test_model_tampering_tbt_uses_neural_gradient_ranking():
    from attacks.model_tampering import TBT

    tbt = TBT(_tbt_args())

    indices = tbt.search_tamper_indices(_FeatureToyModel(), _loader(), device="cpu")

    assert indices == [[1, 1]]
    assert tbt.tamper_indices == indices


def test_model_tampering_tbt_can_quantize_input_model_before_attack():
    from attacks.model_tampering import TBT

    model = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[0.02, 0.031]]))
    tbt = TBT(_tbt_args(tbt_enable_quantization=True))

    processed = tbt.prepare_model(model)

    assert processed is model
    assert not torch.equal(model.weight, torch.tensor([[0.02, 0.031]]))


def test_model_tampering_tbt_optimizes_selected_weights_and_replays_values():
    from attacks.model_tampering import TBT

    model = _FeatureToyModel()
    with torch.no_grad():
        model.fc.weight.copy_(torch.tensor([[0.0, 2.0], [0.0, -2.0]]))
    inputs = torch.zeros(2, 1, 2, 2)
    inputs[0, 0, 0, 1] = 1.0
    inputs[1, 0, 0, 1] = -1.0
    labels = torch.tensor([0, 1])
    loader = torch.utils.data.DataLoader(TensorDataset(inputs, labels), batch_size=2)
    tbt = TBT(
        _tbt_args(
            tbt_tamper_indices=[[1, 0]],
            tbt_tbs_steps=40,
            tbt_tbs_lr=0.5,
        )
    )

    optimized = tbt.optimize_tamper_weights(model, loader, device="cpu")
    replay = tbt.tamper_model(_FeatureToyModel())

    assert tbt.evaluate_model(optimized, loader, device="cpu")["asr"] == 1.0
    assert replay.fc.weight[1, 0] == optimized.fc.weight[1, 0]
