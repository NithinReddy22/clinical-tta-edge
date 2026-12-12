"""
baseline/evaluate.py
====================
YOLOv8 inference and mAP evaluation on any COCO-format dataset.

Usage:
    python baseline/evaluate.py --model yolov8n.pt --data path/to/data.yaml --split val

The script evaluates a pretrained YOLOv8 model on a specified dataset split and
records mAP@0.5, mAP@0.5:0.95, per-class recall, and confidence entropy statistics.

This is Phase 1 of the clinical-tta-edge project.
No adaptation is applied here. This is the baseline.
"""

import argparse
import csv
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Runtime imports — requires: pip install ultralytics
# ---------------------------------------------------------------------------
try:
    from ultralytics import YOLO
    import torch
    import numpy as np
except ImportError as e:
    raise ImportError(
        "Required packages not installed. Run: pip install ultralytics"
    ) from e


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------

def evaluate_loaded_yolo(model: YOLO, data_yaml: str, split: str = "val", device: str = "cpu"):
    """Run YOLOv8 validation directly on an in-memory (potentially TTA-adapted) YOLO instance."""
    model.model.eval()
    for p in model.model.parameters():
        p.requires_grad_(False)

    results = model.val(
        data=data_yaml,
        split=split,
        device=device,
        verbose=False,
        save_json=False,
        conf=0.001,
        iou=0.6,
        project="runs/detect",
    )

    metrics = {
        "data": data_yaml,
        "split": split,
        "device": device,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mAP50": float(results.box.map50),
        "mAP50_95": float(results.box.map),
        "precision": float(results.box.mp),
        "recall": float(results.box.mr),
        "per_class_ap50": results.box.ap50.tolist() if hasattr(results.box, "ap50") else [],
    }
    return metrics, results


def evaluate_online_tta_stream(
    yolo: YOLO,
    data_yaml: str,
    split: str = "val",
    device: str = "cpu",
    adapter=None,
    gated: bool = False,
) -> dict:
    """Prequential (predict-then-adapt) online evaluation over an image stream.

    For every frame t:
      1. Predicts with current weights theta_t (strictly BEFORE any gradient update on frame t)
         and records frame predictions into Ultralytics DetectionValidator metrics.
      2. Conditionally or unconditionally executes adapter.adapt_step(img_t) to produce theta_{t+1}
         for subsequent frames.

    Returns exact COCO mAP metrics together with separated inference vs. adaptation timing,
    skipped-update rate, and adapted parameter counts.
    """
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.utils.checks import check_imgsz

    validator = DetectionValidator(
        args={
            "model": getattr(adapter, "model_path", "yolov8n.pt"),
            "data": data_yaml,
            "split": split,
            "batch": 1,
            "imgsz": 640,
            "conf": 0.001,
            "iou": 0.6,
            "device": device,
            "rect": False,
            "workers": 0,
            "plots": False,
            "save_json": False,
            "verbose": False,
            "val": True,
        }
    )
    validator.training = False
    validator.device = torch.device(device)
    validator.args.quantize = None
    validator.data = check_det_dataset(data_yaml, split=split)

    raw_model = yolo.model.to(validator.device)
    raw_model.eval()
    stride = getattr(raw_model, "stride", torch.tensor([32]))
    validator.stride = int(stride.max().item()) if isinstance(stride, torch.Tensor) else int(stride)
    validator.names = yolo.names
    validator.args.imgsz = check_imgsz(640, stride=validator.stride)
    validator.dataloader = validator.get_dataloader(validator.data.get(split), 1)
    validator.init_metrics(raw_model)

    # Warmup runtime with synthetic input so initial frame timings are unbiased
    dummy = torch.zeros((1, 3, validator.args.imgsz, validator.args.imgsz), device=validator.device, dtype=torch.float32)
    with torch.no_grad():
        for _ in range(2):
            _ = raw_model(dummy)

    if adapter is not None:
        adapter.reset()
        adapter._configure_parameters()
        if gated and hasattr(adapter, "reset_stats"):
            adapter.reset_stats()

    predict_latencies_ms = []
    adapt_latencies_ms = []
    total_latencies_ms = []
    adapted_count = 0
    total_frames = 0

    for batch in validator.dataloader:
        total_frames += 1
        batch = validator.preprocess(batch)

        # Step 1: Online prediction using weights theta_t BEFORE adapting on frame t
        t_pred0 = time.perf_counter()
        with torch.no_grad():
            raw_preds = raw_model(batch["img"])
        preds = validator.postprocess(raw_preds)
        validator.update_metrics(preds, batch)
        pred_ms = (time.perf_counter() - t_pred0) * 1000.0

        # Step 2: Post-prediction adaptation theta_t -> theta_{t+1}
        adapt_ms = 0.0
        did_adapt = False
        if adapter is not None:
            t_adapt0 = time.perf_counter()
            if gated:
                ent = adapter.score_entropy_from_predictions(raw_preds)
                adapter.stats["total_frames"] += 1
                adapter.stats["entropy_history"].append(ent)
                if ent > adapter.entropy_threshold:
                    adapter.adapt_step(batch["img"])
                    did_adapt = True
                    adapter.stats["adapted_frames"] += 1
                else:
                    adapter.stats["skipped_frames"] += 1
                adapter.stats["adaptation_flags"].append(did_adapt)
            else:
                adapter.adapt_step(batch["img"])
                did_adapt = True
            adapt_ms = (time.perf_counter() - t_adapt0) * 1000.0

        if did_adapt:
            adapted_count += 1

        predict_latencies_ms.append(pred_ms)
        adapt_latencies_ms.append(adapt_ms)
        total_latencies_ms.append(pred_ms + adapt_ms)

    validator.gather_stats()
    stats = validator.get_stats()

    adapt_freq_pct = round((adapted_count / total_frames) * 100.0, 2) if total_frames else 0.0
    skipped_updates_pct = round(100.0 - adapt_freq_pct, 2) if adapter is not None else 0.0

    return {
        "evaluation_protocol": "online_prequential",
        "data": data_yaml,
        "split": split,
        "device": device,
        "n_frames": total_frames,
        "mAP50": round(float(stats["metrics/mAP50(B)"]), 4),
        "mAP50_95": round(float(stats["metrics/mAP50-95(B)"]), 4),
        "precision": round(float(stats["metrics/precision(B)"]), 4),
        "recall": round(float(stats["metrics/recall(B)"]), 4),
        "predict_latency_ms": round(float(np.mean(predict_latencies_ms)), 2),
        "adapt_latency_ms": round(float(np.mean(adapt_latencies_ms)), 2),
        "latency_ms": round(float(np.mean(total_latencies_ms)), 2),
        "adaptation_freq_pct": adapt_freq_pct,
        "skipped_updates_pct": skipped_updates_pct,
        "adapted_frames": adapted_count,
        "adapted_params": adapter.adapted_param_count if adapter is not None else 0,
    }


def evaluate(model_path: str, data_yaml: str, split: str = "val", device: str = "cpu"):
    """
    Run YOLOv8 validation on the specified dataset split.

    Args:
        model_path: Path to .pt weights file (e.g. yolov8n.pt).
        data_yaml:  Path to COCO-format data.yaml file.
        split:      Dataset split to evaluate ("val" or "test").
        device:     "cpu" or "cuda:0".

    Returns:
        dict with mAP50, mAP50_95, per-class metrics, and entropy stats.
    """
    model = YOLO(model_path)
    metrics, results = evaluate_loaded_yolo(model, data_yaml=data_yaml, split=split, device=device)
    metrics["model"] = model_path
    return metrics, results


def entropy_from_confidences(pred_confs: list[float]) -> float:
    """
    Compute mean prediction entropy from a list of detection confidences.
    Uses binary entropy: H = -p*log(p) - (1-p)*log(1-p)
    This is an approximation for the adaptation signal.
    """
    if not pred_confs:
        return float("nan")
    confs = np.clip(np.array(pred_confs, dtype=np.float32), 1e-6, 1 - 1e-6)
    entropy = -(confs * np.log(confs) + (1 - confs) * np.log(1 - confs))
    return float(np.mean(entropy))


def collect_confidence_entropy(model_path: str, data_yaml: str,
                               split: str = "val", device: str = "cpu",
                               max_images: int = 500) -> dict:
    """
    Run inference on up to max_images images and collect confidence distributions
    without running full mAP evaluation. Useful for quick entropy diagnostics.

    Returns:
        dict with mean_entropy, median_conf, low_conf_fraction
    """
    from ultralytics import YOLO
    import glob

    model = YOLO(model_path)

    # Parse data.yaml for image directory
    import yaml
    with open(data_yaml) as f:
        data_cfg = yaml.safe_load(f)

    img_dir = data_cfg.get(split, data_cfg.get("val", ""))
    if not os.path.isabs(img_dir):
        img_dir = os.path.join(os.path.dirname(data_yaml), img_dir)

    image_paths = (
        glob.glob(os.path.join(img_dir, "*.jpg")) +
        glob.glob(os.path.join(img_dir, "*.png"))
    )[:max_images]

    all_confs = []
    for img_path in image_paths:
        preds = model(img_path, verbose=False, conf=0.01)
        for result in preds:
            if result.boxes is not None and len(result.boxes):
                confs = result.boxes.conf.cpu().numpy().tolist()
                all_confs.extend(confs)

    return {
        "n_images": len(image_paths),
        "n_detections": len(all_confs),
        "mean_conf": float(np.mean(all_confs)) if all_confs else float("nan"),
        "mean_entropy": entropy_from_confidences(all_confs),
        "low_conf_fraction": float(
            np.mean(np.array(all_confs) < 0.3)
        ) if all_confs else float("nan"),
    }


# ---------------------------------------------------------------------------
# Result logging
# ---------------------------------------------------------------------------

def save_results(metrics: dict, output_dir: str = "experiments/results"):
    """Save metrics to a CSV log and a JSON snapshot."""
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    # JSON snapshot
    json_path = os.path.join(output_dir, f"eval_{ts}.json")
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2)

    # Append to master CSV
    csv_path = os.path.join(output_dir, "results_log.csv")
    write_header = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(metrics)

    print(f"\nResults saved:\n  JSON: {json_path}\n  CSV:  {csv_path}")
    return json_path, csv_path


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Baseline YOLOv8 evaluation — clinical-tta-edge Phase 1"
    )
    parser.add_argument(
        "--model", default="yolov8n.pt",
        help="YOLOv8 weights (default: yolov8n.pt, auto-downloaded from Ultralytics)"
    )
    parser.add_argument(
        "--data", required=True,
        help="Path to COCO-format data.yaml"
    )
    parser.add_argument(
        "--split", default="val",
        choices=["val", "test"],
        help="Dataset split to evaluate"
    )
    parser.add_argument(
        "--device", default="cpu",
        help="Device: cpu or cuda:0"
    )
    parser.add_argument(
        "--entropy-only", action="store_true",
        help="Only collect entropy statistics (fast, no full mAP)"
    )
    parser.add_argument(
        "--max-images", type=int, default=500,
        help="Max images for entropy-only mode"
    )
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print("clinical-tta-edge | Phase 1 Baseline Evaluation")
    print(f"Model:  {args.model}")
    print(f"Data:   {args.data}")
    print(f"Split:  {args.split}")
    print(f"Device: {args.device}")
    print(f"{'='*60}\n")

    if args.entropy_only:
        print("Running entropy-only diagnostics...")
        entropy_stats = collect_confidence_entropy(
            args.model, args.data, args.split, args.device, args.max_images
        )
        print(json.dumps(entropy_stats, indent=2))
        save_results(entropy_stats)
    else:
        print("Running full mAP evaluation (baseline — no adaptation)...")
        metrics, _ = evaluate(args.model, args.data, args.split, args.device)
        print("\n--- Results ---")
        for k, v in metrics.items():
            if k != "per_class_ap50":
                print(f"  {k}: {v}")
        save_results(metrics)


if __name__ == "__main__":
    main()
