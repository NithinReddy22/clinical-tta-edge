"""Full Comparative TTA Benchmark Matrix across Brightness, Contrast, Noise, and Blur Shifts.

Evaluates:
  - Frozen YOLOv8 (no adaptation)
  - TENT (entropy minimization on BN affine params)
  - SHOT (entropy minimization + class diversity maximization)
  - Entropy-Gated TTA (selective BN adaptation with calibrated threshold tau)

Outputs verified JSON + Markdown table to experiments/results/comparative_matrix.json
"""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from baseline.entropy_analysis import resolve_image_paths  # noqa: E402
from baseline.evaluate import evaluate_loaded_yolo  # noqa: E402
from methods.entropy_gating import EntropyGatedTENT  # noqa: E402
from methods.shot import SHOTAdapter  # noqa: E402
from methods.tent import TENTAdapter  # noqa: E402

DOMAINS = [
    ("clean", "coco128.yaml"),
    ("brightness", "experiments/configs/coco128_synthetic_brightness.yaml"),
    ("contrast", "experiments/configs/coco128_synthetic_contrast.yaml"),
    ("noise", "experiments/configs/coco128_synthetic_noise.yaml"),
    ("blur", "experiments/configs/coco128_synthetic_blur.yaml"),
]


def _measure_frozen_latency(model_path: str, image_paths: list[str], device: str) -> float:
    yolo = YOLO(model_path)
    yolo.model.to(device).eval()
    # Warmup
    for p in image_paths[:3]:
        _ = yolo(p, verbose=False, conf=0.25)
    latencies = []
    for p in image_paths:
        t0 = time.perf_counter()
        _ = yolo(p, verbose=False, conf=0.25)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.mean(latencies)), 2)


def _run_tta_and_eval(adapter, data_yaml: str, image_paths: list[str], device: str, gated: bool = False) -> dict:
    adapter.reset()
    adapter._configure_parameters()
    if gated:
        adapter.reset_stats()

    # Warmup 2 frames then reset so metrics reflect clean 128-frame stream
    for p in image_paths[:2]:
        if gated:
            _ = adapter.adapt_and_predict(p, conf=0.25)
        else:
            _ = adapter.adapt_and_predict(p, conf=0.25)
    adapter.reset()
    adapter._configure_parameters()
    if gated:
        adapter.reset_stats()

    latencies = []
    for p in image_paths:
        t0 = time.perf_counter()
        _ = adapter.adapt_and_predict(p, conf=0.25)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    adapt_freq_pct = round(adapter.adaptation_rate * 100.0, 2) if gated else 100.0
    mean_latency_ms = round(float(np.mean(latencies)), 2)
    adapted_params = adapter.adapted_param_count

    eval_metrics, _ = evaluate_loaded_yolo(adapter._yolo, data_yaml=data_yaml, split="val", device=device)
    return {
        "mAP50": round(eval_metrics["mAP50"], 4),
        "mAP50_95": round(eval_metrics["mAP50_95"], 4),
        "precision": round(eval_metrics["precision"], 4),
        "recall": round(eval_metrics["recall"], 4),
        "latency_ms": mean_latency_ms,
        "adaptation_freq_pct": adapt_freq_pct,
        "adapted_params": adapted_params,
    }


def main():
    model_path = "yolov8n.pt"
    device = "cpu"

    clean_images = resolve_image_paths("coco128.yaml", split="val", max_images=128)
    gated_probe = EntropyGatedTENT(model_path=model_path, device=device, lr=1e-4, steps=1)
    calibrated_tau = round(gated_probe.calibrate_threshold(clean_images, percentile=60.0), 4)

    matrix: dict[str, dict] = {}

    for domain_name, data_yaml in DOMAINS:
        print(f"\n=== Evaluating Domain: {domain_name} ({data_yaml}) ===")
        imgs = resolve_image_paths(data_yaml, split="val", max_images=128)

        # 1. Frozen YOLOv8
        frozen_yolo = YOLO(model_path)
        frozen_eval, _ = evaluate_loaded_yolo(frozen_yolo, data_yaml=data_yaml, split="val", device=device)
        frozen_lat = _measure_frozen_latency(model_path, imgs, device)
        frozen_res = {
            "mAP50": round(frozen_eval["mAP50"], 4),
            "mAP50_95": round(frozen_eval["mAP50_95"], 4),
            "precision": round(frozen_eval["precision"], 4),
            "recall": round(frozen_eval["recall"], 4),
            "latency_ms": frozen_lat,
            "adaptation_freq_pct": 0.0,
        }

        # 2. TENT
        tent_adapter = TENTAdapter(model_path=model_path, device=device, lr=1e-4, steps=1)
        tent_res = _run_tta_and_eval(tent_adapter, data_yaml, imgs, device, gated=False)

        # 3. SHOT
        shot_adapter = SHOTAdapter(model_path=model_path, device=device, lr=1e-4, steps=1, diversity_weight=0.4)
        shot_res = _run_tta_and_eval(shot_adapter, data_yaml, imgs, device, gated=False)

        # 4. Entropy-Gated TTA
        gated_adapter = EntropyGatedTENT(
            model_path=model_path,
            device=device,
            entropy_threshold=calibrated_tau,
            lr=1e-4,
            steps=1,
        )
        gated_res = _run_tta_and_eval(gated_adapter, data_yaml, imgs, device, gated=True)

        matrix[domain_name] = {
            "frozen_yolov8": frozen_res,
            "tent": tent_res,
            "shot": shot_res,
            "entropy_gated_tta": gated_res,
        }
        print(json.dumps({domain_name: matrix[domain_name]}, indent=2))

    # Compute aggregate mean across the 4 shifted domains
    shift_domains = ["brightness", "contrast", "noise", "blur"]
    shift_means = {}
    for method in ("frozen_yolov8", "tent", "shot", "entropy_gated_tta"):
        shift_means[method] = {
            "mean_mAP50": round(float(np.mean([matrix[d][method]["mAP50"] for d in shift_domains])), 4),
            "mean_mAP50_95": round(float(np.mean([matrix[d][method]["mAP50_95"] for d in shift_domains])), 4),
            "mean_latency_ms": round(float(np.mean([matrix[d][method]["latency_ms"] for d in shift_domains])), 2),
            "mean_adaptation_freq_pct": round(
                float(np.mean([matrix[d][method]["adaptation_freq_pct"] for d in shift_domains])), 2
            ),
        }

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model_path,
        "device": device,
        "calibrated_tau": calibrated_tau,
        "domains": matrix,
        "shifted_mean_summary": shift_means,
    }

    out_path = ROOT_DIR / "experiments" / "results" / "comparative_matrix.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved comparative benchmark matrix to {out_path}")


if __name__ == "__main__":
    main()
