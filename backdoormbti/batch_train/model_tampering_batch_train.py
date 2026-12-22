"""
Batch entry for model-tampering attacks.

This path is separate from data-poisoning attacks in atk_batch_train.py. It loads a
clean model, optionally applies the model-tampering attack's preprocessing (for
example 8-bit quantization), runs the tampering algorithm, and saves clean/backdoor
model artifacts plus metrics.
"""

import argparse
import importlib
import json
import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.append("../")

from configs.settings import BASE_DIR
from eval.sl_learning_eval import SupervisedLearningEval
from utils.args import add_yaml_to_args, init_args
from utils.data import get_dataloader, load_dataset
from utils.io import get_cfg_path_by_args, get_log_path_by_args, init_folders
from utils.log import configure_logger
from utils.model import load_model, load_poisoned_model
from utils.wrapper import get_data_spec_class_by_args, snake_to_camel


def _json_safe(value):
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _use_fast_host_to_device_path(args):
    return torch.cuda.is_available() and str(args.device).startswith("cuda")


def set_run_seed(args):
    seed = int(getattr(args, "random_seed", 0) or 0)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_model_tampering_attack_by_args(args):
    try:
        module_path = f"attacks.model_tampering.{args.attack_name.lower()}"
        class_name = snake_to_camel(args.attack_name)
        module = importlib.import_module(module_path)
        return getattr(module, class_name)
    except (ModuleNotFoundError, AttributeError) as exc:
        raise ValueError(f"Invalid model tampering attack: {args.attack_name}") from exc


def _get_save_folder_path(args):
    folder_name = f"model-tampering-{args.dataset}-{args.attack_name}-{args.model_name}"
    return BASE_DIR / "data" / folder_name


def apply_model_tampering(args, attack, model, calibration_loader):
    clean_model = attack.prepare_model(model)
    attack.search_tamper_indices(clean_model, calibration_loader, device=args.device)
    attack.optimize_trigger(clean_model, calibration_loader, device=args.device)
    attack.optimize_tamper_weights(clean_model, calibration_loader, device=args.device)
    return clean_model


def model_tampering_train(args):
    train_log_path = get_log_path_by_args(
        data_type="model_tampering",
        attack_name=args.attack_name,
        dataset=args.dataset,
        model_name=args.model_name,
        pratio=getattr(args, "pratio", 0),
        noise=getattr(args, "add_noise", False),
        mislabel=getattr(args, "mislabel", False),
    )
    logger_name = "model_tampering"
    logger = configure_logger(
        name=logger_name, log_file=train_log_path / "training.log", log_level="debug"
    )
    args.logger = logging.getLogger(logger_name)
    args.save_folder_name = train_log_path

    DSW, collate_fn = get_data_spec_class_by_args(args, "all")
    clean_test_set = load_dataset(args, train=False)
    clean_test_loader = get_dataloader(
        dataset=DSW(clean_test_set),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        shuffle=False,
        pin_memory=_use_fast_host_to_device_path(args),
        persistent_workers=args.num_workers > 0,
    )
    calibration_loader = clean_test_loader

    Attack = get_model_tampering_attack_by_args(args)
    attack = Attack(args)
    model = (
        load_poisoned_model(args)
        if getattr(args, "load_poisoned_model", False)
        else load_model(args)
    )
    clean_model = attack.prepare_model(model)

    save_folder_path = _get_save_folder_path(args)
    save_folder_path.mkdir(parents=True, exist_ok=True)
    if getattr(args, "save_clean_model", True):
        torch.save(clean_model.state_dict(), save_folder_path / f"{args.i}_clean.pth")

    attacked_model = apply_model_tampering(
        args, attack, clean_model, calibration_loader
    )
    args.model = attacked_model
    metrics = attack.evaluate_model(
        attacked_model, clean_test_loader, device=args.device
    )

    if getattr(args, "save_attacked_model", True):
        torch.save(
            attacked_model.state_dict(), save_folder_path / f"{args.i}_tampered.pth"
        )
    with open(save_folder_path / f"{args.i}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(_json_safe(metrics), f, ensure_ascii=False, indent=2, sort_keys=True)
    with open(train_log_path / "train_args.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({k: str(v) for k, v in vars(args).items() if v is not None}, f)

    logger.info(f"model tampering metrics: {metrics}")
    return metrics


if __name__ == "__main__":
    torch.set_float32_matmul_precision("medium")
    init_folders()
    parser = argparse.ArgumentParser()
    init_args(parser)
    parser.add_argument("--batch_number", type=int, default=1)
    parser.add_argument("--i", type=int, default=0)
    args = parser.parse_args()
    conf_path = get_cfg_path_by_args(args, "attacks")
    add_yaml_to_args(args, conf_path)
    args.data_type = getattr(args, "model_data_type", "image")
    for i in range(args.batch_number):
        args.i = i
        set_run_seed(args)
        model_tampering_train(args)
