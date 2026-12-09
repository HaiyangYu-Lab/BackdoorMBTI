import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

BACKDOORMBTI_DIR = Path(__file__).resolve().parents[1] / "backdoormbti"
if str(BACKDOORMBTI_DIR) not in sys.path:
    sys.path.insert(0, str(BACKDOORMBTI_DIR))

from eval.sl_learning_eval import SupervisedLearningEval
from models.custom import AudioCNN
from train.sl_learning_train import SupervisedLearningTrain
from utils.collate_fn import AudioCollator
from utils.model import load_model


class _FakeFeatureExtractor:
    def __init__(self):
        self.calls = []

    def __call__(self, waveforms, sampling_rate, padding, return_tensors):
        self.calls.append(
            {
                "waveforms": waveforms,
                "sampling_rate": sampling_rate,
                "padding": padding,
                "return_tensors": return_tensors,
            }
        )
        max_len = max(len(waveform) for waveform in waveforms)
        input_values = torch.zeros(len(waveforms), max_len)
        attention_mask = torch.zeros(len(waveforms), max_len, dtype=torch.long)
        for idx, waveform in enumerate(waveforms):
            input_values[idx, : len(waveform)] = torch.as_tensor(waveform)
            attention_mask[idx, : len(waveform)] = 1
        return {"input_values": input_values, "attention_mask": attention_mask}


class _FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.kwargs = None
        self.args = None

    def forward(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        batch_size = kwargs["input_values"].shape[0] if kwargs else args[0].shape[0]
        logits = torch.arange(batch_size * 2, dtype=torch.float32).reshape(batch_size, 2)
        return SimpleNamespace(logits=logits * self.weight)


class _FakeSequenceClassifier(torch.nn.Module):
    loaded_paths = []

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    @classmethod
    def from_pretrained(cls, model_path, config):
        cls.loaded_paths.append((model_path, config.num_labels))
        return cls()


class _FakeConfig:
    loaded_paths = []

    def __init__(self):
        self.num_labels = None
        self.updated = None

    @classmethod
    def from_pretrained(cls, model_path):
        cls.loaded_paths.append(model_path)
        return cls()

    def update(self, values):
        self.updated = values


class _FakeAutoFeatureExtractor:
    loaded_paths = []

    @classmethod
    def from_pretrained(cls, model_path):
        cls.loaded_paths.append(model_path)
        return _FakeFeatureExtractor()


def _train_args(**overrides):
    values = {
        "model": _FakeModel(),
        "client_optimizer": "sgd",
        "lr": 0.01,
        "weight_decay": 0.0,
        "lr_scheduler": None,
        "device": torch.device("cpu"),
        "epochs": 1,
        "data_type": "audio",
        "audio_model_family": "hf_audio_classification",
        "audio_preprocess_on_device": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_hf_audio_collator_uses_feature_extractor_and_preserves_labels():
    feature_extractor = _FakeFeatureExtractor()
    args = SimpleNamespace(
        classes=["yes", "no"],
        pre_trans=feature_extractor,
        audio_model_family="hf_audio_classification",
    )
    collator = AudioCollator(args)
    batch = [
        (torch.tensor([[0.1, 0.2, 0.3]]), 16000, "yes", 1, "no"),
        (torch.tensor([[0.4, 0.5]]), 16000, "no", 0, "yes"),
    ]

    inputs, targets, is_poison, pre_targets = collator(batch)

    assert set(inputs) == {"input_values", "attention_mask"}
    assert inputs["input_values"].shape == (2, 3)
    assert targets.tolist() == [0, 1]
    assert is_poison.tolist() == [1, 0]
    assert pre_targets.tolist() == [1, 0]
    assert feature_extractor.calls[0]["sampling_rate"] == 16000
    assert feature_extractor.calls[0]["padding"] is True
    assert feature_extractor.calls[0]["return_tensors"] == "pt"


def test_hf_audio_collator_rejects_mixed_sample_rates():
    args = SimpleNamespace(
        classes=["yes"],
        pre_trans=_FakeFeatureExtractor(),
        audio_model_family="hf_audio_classification",
    )
    collator = AudioCollator(args)
    batch = [
        (torch.tensor([[0.1, 0.2]]), 16000, "yes", 0, "yes"),
        (torch.tensor([[0.3, 0.4]]), 44100, "yes", 0, "yes"),
    ]

    with pytest.raises(ValueError, match="one sample rate"):
        collator(batch)

def test_hf_audio_collator_resamples_to_feature_extractor_rate(monkeypatch):
    feature_extractor = _FakeFeatureExtractor()
    feature_extractor.sampling_rate = 16000
    args = SimpleNamespace(
        classes=["yes"],
        pre_trans=feature_extractor,
        audio_model_family="hf_audio_classification",
    )
    calls = []

    def fake_resample(waveform, orig_freq, new_freq):
        calls.append((orig_freq, new_freq))
        return waveform

    monkeypatch.setattr("torchaudio.functional.resample", fake_resample)
    collator = AudioCollator(args)
    batch = [
        (torch.tensor([[0.1, 0.2]]), 44100, "yes", 0, "yes"),
        (torch.tensor([[0.3, 0.4]]), 16000, "yes", 0, "yes"),
    ]

    collator(batch)

    assert calls == [(44100, 16000)]
    assert feature_extractor.calls[0]["sampling_rate"] == 16000


def test_train_audio_forward_extracts_hf_logits_from_dict_inputs():
    args = _train_args()
    trainer = SupervisedLearningTrain(trainloader=[], args=args)
    inputs = {"input_values": torch.ones(2, 4), "attention_mask": torch.ones(2, 4)}

    logits = trainer._extract_logits(trainer._forward_audio_model(inputs))

    assert logits.shape == (2, 2)
    assert args.model.args == ()
    assert set(args.model.kwargs) == {"input_values", "attention_mask"}


def test_eval_audio_forward_extracts_hf_logits_from_dict_inputs():
    args = _train_args()
    evaluator = SupervisedLearningEval([], [], args)
    inputs = {"input_values": torch.ones(2, 4), "attention_mask": torch.ones(2, 4)}

    logits = evaluator._extract_logits(evaluator._forward_audio_model(inputs))

    assert logits.shape == (2, 2)
    assert args.model.args == ()
    assert set(args.model.kwargs) == {"input_values", "attention_mask"}


def test_tensor_audio_forward_stays_supported():
    args = _train_args(audio_model_family=None)
    trainer = SupervisedLearningTrain(trainloader=[], args=args)
    inputs = torch.ones(2, 1, 4)

    logits = trainer._extract_logits(trainer._forward_audio_model(inputs))

    assert logits.shape == (2, 2)
    assert args.model.kwargs == {}
    assert args.model.args == (inputs,)


def test_load_model_registers_wav2vec2_and_hubert(monkeypatch):
    import utils.model as model_utils

    _FakeAutoFeatureExtractor.loaded_paths = []
    _FakeConfig.loaded_paths = []
    _FakeSequenceClassifier.loaded_paths = []

    monkeypatch.setattr("transformers.AutoFeatureExtractor", _FakeAutoFeatureExtractor)
    monkeypatch.setattr("transformers.AutoConfig", _FakeConfig)
    monkeypatch.setattr("transformers.Wav2Vec2ForSequenceClassification", _FakeSequenceClassifier)
    monkeypatch.setattr("transformers.HubertForSequenceClassification", _FakeSequenceClassifier)

    for model_name in ["wav2vec2", "hubert"]:
        args = SimpleNamespace(
            model_name=model_name,
            model_path=None,
            use_local=False,
            num_classes=3,
            device=torch.device("cpu"),
        )

        model = load_model(args)

        assert isinstance(model, _FakeSequenceClassifier)
        assert args.audio_model_family == "hf_audio_classification"
        assert isinstance(args.pre_trans, _FakeFeatureExtractor)
        assert args.audio_preprocess_on_device is False

    assert _FakeAutoFeatureExtractor.loaded_paths == [
        model_utils.HF_AUDIO_MODEL_PATHS["wav2vec2"],
        model_utils.HF_AUDIO_MODEL_PATHS["hubert"],
    ]
    assert _FakeSequenceClassifier.loaded_paths == [
        (model_utils.HF_AUDIO_MODEL_PATHS["wav2vec2"], 3),
        (model_utils.HF_AUDIO_MODEL_PATHS["hubert"], 3),
    ]


@pytest.mark.parametrize("batch_size", [1, 2])
def test_audiocnn_trains_and_predicts_one_label_per_sample(batch_size):
    model = AudioCNN(n_input=1, n_output=3, n_channel=2)
    args = _train_args(
        model=model, audio_model_family=None, logger=logging.getLogger(__name__)
    )
    waveforms = torch.randn(batch_size, 1, 16000)
    labels = torch.arange(batch_size)
    trainer = SupervisedLearningTrain([(waveforms, labels)], args)
    trainer._train_model_for_audio()

    model.eval()
    with torch.no_grad():
        expected = model(waveforms).argmax(dim=-1).flatten()
    evaluator = SupervisedLearningEval([], [], args)
    assert evaluator._test_model_for_audio([(waveforms, expected)]) == 1.0
