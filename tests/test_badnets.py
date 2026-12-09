import argparse

import torch
from torch.utils.data import TensorDataset

from attacks.image import Badnet
from configs.settings import BASE_DIR
from utils.args import add_yaml_to_args, init_args


def test_make_poison_data(tmp_path):
    parser = argparse.ArgumentParser()
    init_args(parser)
    args = parser.parse_args([])
    add_yaml_to_args(args, BASE_DIR / "configs/attacks/image/badnet.yaml")
    args.save_folder_name = tmp_path
    dataset = TensorDataset(torch.zeros(1, 3, 32, 32), torch.tensor([1]))
    sample = dataset[0]

    image, label, is_poison, original_label = Badnet(dataset, args).make_poison_data(
        sample
    )

    assert image.shape == sample[0].shape
    assert not torch.equal(image, sample[0])
    assert label == args.attack_target
    assert is_poison == 1
    assert original_label == sample[1] == 1
