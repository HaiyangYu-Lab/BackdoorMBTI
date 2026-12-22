from pathlib import Path
from types import SimpleNamespace
import argparse
import csv
import json
import sys
import time

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import CIFAR10
from torchvision.models import resnet18

repo = Path("/home/yuhaiyang/BackdoorMBTI")
sys.path.insert(0, str(repo / "backdoormbti"))
from attacks.model_tampering import TBT


def checkpoint_id(path):
    return path.stem


def find_clean_checkpoints(root, limit):
    paths = sorted(
        Path(root).glob("*.pth"),
        key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem,
    )
    return paths[:limit]


def load_model(path, device):
    state_dict = torch.load(path, map_location="cpu")
    model = resnet18(num_classes=10)
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def make_attack(args):
    attack_args = SimpleNamespace(
        attack_target=args.target,
        input_height=32,
        input_width=32,
        num_classes=10,
        tbt_enable_quantization=args.quantize,
        tbt_quantization_bits=8,
        tbt_trigger_start=args.trigger_start,
        tbt_trigger_end=args.trigger_end,
        tbt_trigger_value=0.5,
        tbt_tamper_layer="fc.weight",
        tbt_tamper_indices=[],
        tbt_tamper_value=0.0,
        tbt_search_method="ngr",
        tbt_search_topk=args.wb,
        tbt_search_batches=1,
        tbt_trigger_optimization_steps=args.trigger_steps,
        tbt_trigger_optimization_lr=0.1,
        tbt_trigger_beta=100.0,
        tbt_tbs_steps=args.tbs_steps,
        tbt_tbs_lr=args.tbs_lr,
        tbt_tbs_clean_loss_weight=1.0,
        tbt_tbs_poison_loss_weight=1.0,
        tbt_tbs_clean_target_margin_weight=0.0,
    )
    return TBT(attack_args)


def write_json(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)


def metrics_row(
    source_id, label, model_path, source_path, attack, metrics, args, artifact_path=None
):
    return {
        "source_id": source_id,
        "label": label,
        "model_path": str(model_path),
        "source_clean_path": str(source_path),
        "attack": attack,
        "dataset": "cifar10",
        "arch": "resnet18",
        "target": args.target,
        "tap": ((args.trigger_end - args.trigger_start) ** 2) / (32 * 32),
        "wb": metrics.get("wb"),
        "nb": metrics.get("nb"),
        "quantized": args.quantize,
        "acc": metrics.get("acc"),
        "asr": metrics.get("asr"),
        "ra": metrics.get("ra"),
        "sr": metrics.get("sr"),
        "artifact_path": str(artifact_path) if artifact_path else "",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--clean-root",
        default="/home/yuhaiyang/models-backup/clean_model/cifar10/resnet18",
    )
    parser.add_argument(
        "--output-root",
        default=str(repo / "backdoormbti" / "data" / "tbt_model_tampering_pairs"),
    )
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--target", type=int, default=2)
    parser.add_argument("--wb", type=int, default=150)
    parser.add_argument("--trigger-start", type=int, default=21)
    parser.add_argument("--trigger-end", type=int, default=31)
    parser.add_argument("--trigger-steps", type=int, default=800)
    parser.add_argument("--tbs-steps", type=int, default=200)
    parser.add_argument("--tbs-lr", type=float, default=0.5)
    parser.add_argument("--calibration-samples", type=int, default=128)
    parser.add_argument("--eval-samples", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--quantize", action="store_true", default=True)
    parser.add_argument("--no-quantize", dest="quantize", action="store_false")
    parser.add_argument("--resume", action="store_true", default=True)
    args = parser.parse_args()

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_root = Path(args.output_root)
    clean_dir = output_root / "clean"
    backdoor_dir = output_root / "backdoor"
    trigger_dir = output_root / "triggers"
    metrics_dir = output_root / "metrics"
    for d in [clean_dir, backdoor_dir, trigger_dir, metrics_dir]:
        d.mkdir(parents=True, exist_ok=True)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010]),
        ]
    )
    testset = CIFAR10(
        root=repo / "backdoormbti" / "data" / "cifar10",
        train=False,
        download=False,
        transform=transform,
    )
    eval_indices = range(min(args.eval_samples, len(testset)))
    eval_loader = DataLoader(
        Subset(testset, eval_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    ckpts = find_clean_checkpoints(args.clean_root, args.count)
    manifest_rows = []
    manifest_path = output_root / "manifest.csv"
    if not ckpts:
        raise RuntimeError(f"No clean checkpoints found in {args.clean_root}")
    print(f"device={device} count={len(ckpts)} output={output_root}", flush=True)

    for idx, ckpt in enumerate(ckpts):
        source_id = checkpoint_id(ckpt)
        clean_path = clean_dir / f"{source_id}_quant_clean.pth"
        backdoor_path = (
            backdoor_dir / f"{source_id}_tbt_target{args.target}_wb{args.wb}.pth"
        )
        artifact_path = trigger_dir / f"{source_id}_tbt_artifacts.pt"
        metrics_path = metrics_dir / f"{source_id}_metrics.json"
        done = (
            backdoor_path.exists()
            and clean_path.exists()
            and artifact_path.exists()
            and metrics_path.exists()
        )
        if args.resume and done:
            with open(metrics_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            manifest_rows.extend(payload["manifest_rows"])
            print(f"[{idx+1}/{len(ckpts)}] skip source={source_id}", flush=True)
            continue

        start = time.perf_counter()
        model = load_model(ckpt, device)
        attack = make_attack(args)
        model = attack.prepare_model(model)
        clean_metrics = attack.evaluate_model(model, eval_loader, device=device)
        torch.save(model.state_dict(), clean_path)

        cal_start = (idx * args.calibration_samples) % max(
            1, len(testset) - args.calibration_samples
        )
        cal_indices = range(cal_start, cal_start + args.calibration_samples)
        calibration_loader = DataLoader(
            Subset(testset, cal_indices),
            batch_size=args.calibration_samples,
            shuffle=False,
            num_workers=2,
            pin_memory=(device.type == "cuda"),
        )

        attack.search_tamper_indices(model, calibration_loader, device=device)
        attack.optimize_trigger(model, calibration_loader, device=device)
        attack.optimize_tamper_weights(model, calibration_loader, device=device)
        backdoor_metrics = attack.evaluate_model(model, eval_loader, device=device)
        torch.save(model.state_dict(), backdoor_path)
        torch.save(
            {
                "trigger_pattern": attack.trigger_pattern.detach().cpu(),
                "tamper_indices": attack.tamper_indices,
                "tamper_values": getattr(attack, "tamper_values", []),
                "config": vars(args),
            },
            artifact_path,
        )

        elapsed = time.perf_counter() - start
        clean_row = metrics_row(
            source_id, 0, clean_path, ckpt, "none", clean_metrics, args
        )
        backdoor_row = metrics_row(
            source_id,
            1,
            backdoor_path,
            ckpt,
            "tbt",
            backdoor_metrics,
            args,
            artifact_path,
        )
        payload = {
            "source_id": source_id,
            "elapsed_seconds": elapsed,
            "clean_metrics": clean_metrics,
            "backdoor_metrics": backdoor_metrics,
            "manifest_rows": [clean_row, backdoor_row],
        }
        write_json(metrics_path, payload)
        manifest_rows.extend(payload["manifest_rows"])
        print(
            f'[{idx+1}/{len(ckpts)}] source={source_id} clean_acc={clean_metrics["acc"]:.4f} '
            f'bd_acc={backdoor_metrics["acc"]:.4f} asr={backdoor_metrics["asr"]:.4f} '
            f'wb={backdoor_metrics["wb"]} time={elapsed:.1f}s',
            flush=True,
        )

        with open(manifest_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
            writer.writeheader()
            writer.writerows(manifest_rows)

    if manifest_rows:
        with open(manifest_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
            writer.writeheader()
            writer.writerows(manifest_rows)
    print(f"manifest={manifest_path}", flush=True)


if __name__ == "__main__":
    main()
