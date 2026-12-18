"""Cross-generator evaluation script (e.g. test a CIFAKE-trained model on GenImage subsets).

Usage:
    python ml/evaluate.py --weights backend/weights/best_model.pt --eval-dir path/to/genimage_sdxl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from train_cifake import BinaryImageDataset, build_model, evaluate_loader


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark a trained detector across generator datasets")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, required=True, help="Folder containing REAL/ and FAKE/ subdirs")
    parser.add_argument("--label", type=str, default=None, help="Generator label (defaults to folder name)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument(
        "--metrics-json",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs" / "metrics.json",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.weights, map_location=device, weights_only=True)
    arch = ckpt.get("arch", "efficientnet_b0")
    image_size = int(ckpt.get("image_size", 224))

    model = build_model(arch, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    dataset = BinaryImageDataset(args.eval_dir, transform=eval_tf, max_per_class=args.max_per_class)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)
    results = evaluate_loader(model, loader, nn.CrossEntropyLoss(), device)
    generator_name = args.label or args.eval_dir.name

    print(
        f"[{generator_name}] samples={results['num_samples']} | "
        f"acc={results['accuracy']:.4f} | precision={results['precision']:.4f} | "
        f"recall={results['recall']:.4f} | f1={results['f1']:.4f} | auc={results['roc_auc']:.4f}"
    )

    # Append cross-generator benchmark to ml/outputs/metrics.json if present
    if args.metrics_json.exists():
        data = json.loads(args.metrics_json.read_text(encoding="utf-8"))
        entries = [e for e in data.get("cross_generator_results", []) if e.get("generator") != generator_name]
        entries.append(
            {
                "generator": generator_name,
                "num_samples": results["num_samples"],
                "accuracy": results["accuracy"],
                "precision": results["precision"],
                "recall": results["recall"],
                "f1": results["f1"],
                "roc_auc": results["roc_auc"],
                "ece": results["ece"],
            }
        )
        data["cross_generator_results"] = entries
        args.metrics_json.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"Updated cross-generator table in {args.metrics_json}")


if __name__ == "__main__":
    main()
