"""Full Online Prequential TTA Benchmark Matrix across Brightness, Contrast, Noise, and Blur Shifts.

Evaluates frame-by-frame online (predict-then-adapt) performance so every frame's prediction is
recorded BEFORE the adaptation update triggered by that frame:
  - Frozen YOLOv8 (no adaptation)
  - TENT (entropy minimization on BN affine params)
  - SHOT (entropy minimization + class diversity maximization)
  - Entropy-Gated TTA (selective BN adaptation with calibrated threshold tau)

Explicitly separates skipped backward updates (%), adaptation-phase time savings (%), and
overall end-to-end wall-clock compute savings vs. continuous TENT (%).

Outputs verified JSON to experiments/results/comparative_matrix.json
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from baseline.entropy_analysis import resolve_image_paths  # noqa: E402
from baseline.evaluate import evaluate_online_tta_stream  # noqa: E402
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


def main():
    model_path = "yolov8n.pt"
    device = "cpu"

    clean_images = resolve_image_paths("coco128.yaml", split="val", max_images=128)
    gated_probe = EntropyGatedTENT(model_path=model_path, device=device, lr=1e-4, steps=1)
    calibrated_tau = round(gated_probe.calibrate_threshold(clean_images, percentile=60.0), 4)

    matrix: dict[str, dict] = {}

    for domain_name, data_yaml in DOMAINS:
        print(f"\n=== Online Prequential Evaluation: {domain_name} ({data_yaml}) ===")

        # 1. Frozen YOLOv8 (predict-only, zero adaptation)
        frozen_yolo = YOLO(model_path)
        frozen_res = evaluate_online_tta_stream(
            frozen_yolo, data_yaml=data_yaml, split="val", device=device, adapter=None
        )

        # 2. TENT (online predict-then-adapt on every frame)
        tent_adapter = TENTAdapter(model_path=model_path, device=device, lr=1e-4, steps=1)
        tent_res = evaluate_online_tta_stream(
            tent_adapter._yolo, data_yaml=data_yaml, split="val", device=device, adapter=tent_adapter, gated=False
        )

        # 3. SHOT (online predict-then-adapt on every frame)
        shot_adapter = SHOTAdapter(model_path=model_path, device=device, lr=1e-4, steps=1, diversity_weight=0.4)
        shot_res = evaluate_online_tta_stream(
            shot_adapter._yolo, data_yaml=data_yaml, split="val", device=device, adapter=shot_adapter, gated=False
        )

        # 4. Entropy-Gated TTA (online predict -> score entropy -> conditionally adapt)
        gated_adapter = EntropyGatedTENT(
            model_path=model_path,
            device=device,
            entropy_threshold=calibrated_tau,
            lr=1e-4,
            steps=1,
        )
        gated_res = evaluate_online_tta_stream(
            gated_adapter._yolo, data_yaml=data_yaml, split="val", device=device, adapter=gated_adapter, gated=True
        )
        tent_total = max(tent_res["latency_ms"], 1e-6)
        tent_adapt = max(tent_res["adapt_latency_ms"], 1e-6)
        gated_res["adapt_phase_savings_vs_tent_pct"] = round(
            (1.0 - gated_res["adapt_latency_ms"] / tent_adapt) * 100.0, 2
        )
        gated_res["overall_compute_savings_vs_tent_pct"] = round(
            (1.0 - gated_res["latency_ms"] / tent_total) * 100.0, 2
        )

        matrix[domain_name] = {
            "frozen_yolov8": frozen_res,
            "tent": tent_res,
            "shot": shot_res,
            "entropy_gated_tta": gated_res,
        }
        print(json.dumps({domain_name: matrix[domain_name]}, indent=2))

    # Aggregate means across the 4 shifted domains
    shift_domains = ["brightness", "contrast", "noise", "blur"]
    shift_means = {}
    for method in ("frozen_yolov8", "tent", "shot", "entropy_gated_tta"):
        summary = {
            "mean_mAP50": round(float(np.mean([matrix[d][method]["mAP50"] for d in shift_domains])), 4),
            "mean_mAP50_95": round(float(np.mean([matrix[d][method]["mAP50_95"] for d in shift_domains])), 4),
            "mean_predict_latency_ms": round(
                float(np.mean([matrix[d][method]["predict_latency_ms"] for d in shift_domains])), 2
            ),
            "mean_adapt_latency_ms": round(
                float(np.mean([matrix[d][method]["adapt_latency_ms"] for d in shift_domains])), 2
            ),
            "mean_latency_ms": round(float(np.mean([matrix[d][method]["latency_ms"] for d in shift_domains])), 2),
            "mean_adaptation_freq_pct": round(
                float(np.mean([matrix[d][method]["adaptation_freq_pct"] for d in shift_domains])), 2
            ),
            "mean_skipped_updates_pct": round(
                float(np.mean([matrix[d][method]["skipped_updates_pct"] for d in shift_domains])), 2
            ),
        }
        if method == "entropy_gated_tta":
            summary["mean_adapt_phase_savings_vs_tent_pct"] = round(
                float(np.mean([matrix[d][method]["adapt_phase_savings_vs_tent_pct"] for d in shift_domains])), 2
            )
            summary["mean_overall_compute_savings_vs_tent_pct"] = round(
                float(np.mean([matrix[d][method]["overall_compute_savings_vs_tent_pct"] for d in shift_domains])), 2
            )
        shift_means[method] = summary

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "evaluation_protocol": "online_prequential_predict_then_adapt",
        "model": model_path,
        "device": device,
        "calibrated_tau": calibrated_tau,
        "domains": matrix,
        "shifted_mean_summary": shift_means,
    }

    out_path = ROOT_DIR / "experiments" / "results" / "comparative_matrix.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved online prequential benchmark matrix to {out_path}")


if __name__ == "__main__":
    main()
