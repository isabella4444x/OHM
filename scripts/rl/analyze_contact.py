#!/usr/bin/env python3
"""Analyze saved contact-sensor sequences without rerunning IsaacSim."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def binary_metrics(desired: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    tp = int(np.logical_and(desired, actual).sum())
    fn = int(np.logical_and(desired, ~actual).sum())
    fp = int(np.logical_and(~desired, actual).sum())
    tn = int(np.logical_and(~desired, ~actual).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    return {
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mismatch": (fp + fn) / max(tp + fn + fp + tn, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument(
        "--contact-files",
        "--motion-files",
        dest="contact_files",
        nargs="+",
        type=Path,
        help="Contact-result NPZs corresponding to the diagnostics inputs",
    )
    parser.add_argument("--desired-object-distance-threshold", type=float)
    parser.add_argument("--desired-terrain-distance-threshold", type=float)
    parser.add_argument("--threshold-min", type=float, default=1.0)
    parser.add_argument("--threshold-max", type=float, default=100.0)
    parser.add_argument("--threshold-step", type=float, default=0.5)
    parser.add_argument("--candidate-weights", type=float, nargs="+", default=[0.05, 0.1, 0.25, 0.5, 1.0])
    parser.add_argument("--max-reward-fraction", type=float, default=0.1)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()

    datasets = []
    for path in args.inputs:
        with np.load(path, allow_pickle=False) as data:
            datasets.append({name: np.asarray(data[name]) for name in data.files})
        datasets[-1]["name"] = path.parent.name

    if args.contact_files:
        if len(args.contact_files) != len(datasets):
            raise ValueError("--contact-files must contain one path per diagnostics input")
        desired_thresholds = {
            "object": args.desired_object_distance_threshold,
            "terrain": args.desired_terrain_distance_threshold,
        }
        for data, contact_path in zip(datasets, args.contact_files):
            with np.load(contact_path, allow_pickle=False) as contact_data:
                distances = np.asarray(contact_data["contact_distance"])
                motion_targets = np.asarray(contact_data["contact_target_names"]).astype(str).tolist()
            if "motion_step" in data:
                frame_ids = np.asarray(data["motion_step"], dtype=np.int64)
            else:
                frame_ids = np.rint(np.asarray(data["motion_phase"]) * (distances.shape[0] - 1)).astype(np.int64)
            frame_ids = np.clip(frame_ids, 0, distances.shape[0] - 1)
            rebuilt = np.asarray(data["desired_contact"], dtype=bool).copy()
            diagnostic_targets = np.asarray(data["target_names"]).astype(str).tolist()
            for target_name, threshold in desired_thresholds.items():
                if threshold is None or target_name not in diagnostic_targets or target_name not in motion_targets:
                    continue
                diagnostic_index = diagnostic_targets.index(target_name)
                motion_index = motion_targets.index(target_name)
                rebuilt[:, :, diagnostic_index] = distances[frame_ids, :, motion_index] <= threshold
            data["desired_contact"] = rebuilt

    part_names = datasets[0]["part_names"].astype(str).tolist()
    target_names = datasets[0]["target_names"].astype(str).tolist()
    for data in datasets[1:]:
        if data["part_names"].astype(str).tolist() != part_names or data["target_names"].astype(str).tolist() != target_names:
            raise ValueError("All diagnostics must use the same part and target ordering")

    thresholds = np.arange(
        args.threshold_min,
        args.threshold_max + 0.5 * args.threshold_step,
        args.threshold_step,
    )
    chosen: dict[str, float] = {}
    summary: dict[str, object] = {
        "inputs": [str(path) for path in args.inputs],
        "contact_files": None if not args.contact_files else [str(path) for path in args.contact_files],
        "desired_object_distance_threshold": args.desired_object_distance_threshold,
        "desired_terrain_distance_threshold": args.desired_terrain_distance_threshold,
        "targets": {},
    }
    print(f"Loaded {len(datasets)} rollouts; parts={len(part_names)} targets={target_names}")
    for target_index, target_name in enumerate(target_names):
        rows = []
        for threshold in thresholds:
            per_dataset = []
            pooled_desired = []
            pooled_actual = []
            for data in datasets:
                desired = data["desired_contact"][:, :, target_index].astype(bool)
                actual = data["force_magnitude"][:, :, target_index] > threshold
                per_dataset.append(binary_metrics(desired, actual))
                pooled_desired.append(desired)
                pooled_actual.append(actual)
            pooled = binary_metrics(np.concatenate(pooled_desired), np.concatenate(pooled_actual))
            macro_f1 = float(np.mean([metrics["f1"] for metrics in per_dataset]))
            rows.append((float(threshold), macro_f1, pooled, per_dataset))
        best = max(rows, key=lambda row: (row[1], row[2]["f1"]))
        chosen[target_name] = best[0]
        print(
            f"Unified {target_name:7s}: {best[0]:5.1f} N  "
            f"macro-F1={best[1]:.3f} pooled-F1={best[2]['f1']:.3f} "
            f"P={best[2]['precision']:.3f} R={best[2]['recall']:.3f}"
        )
        per_task = {}
        for data, metrics in zip(datasets, best[3]):
            per_task[str(data["name"])] = metrics
            print(
                f"  {str(data['name']):36s} F1={metrics['f1']:.3f} "
                f"P={metrics['precision']:.3f} R={metrics['recall']:.3f}"
            )
        summary["targets"][target_name] = {
            "threshold": best[0],
            "macro_f1": best[1],
            "pooled": best[2],
            "per_task": per_task,
        }

    reward_rows = []
    for data in datasets:
        if "base_reward" not in data or "dt" not in data:
            continue
        actual = np.zeros_like(data["desired_contact"], dtype=bool)
        for target_index, target_name in enumerate(target_names):
            actual[:, :, target_index] = data["force_magnitude"][:, :, target_index] > chosen[target_name]
        raw_correctness = np.logical_and(data["desired_contact"], actual).sum(axis=(1, 2))
        reward_rows.append((data, raw_correctness))

    if reward_rows:
        base_rewards = np.concatenate([data["base_reward"].reshape(-1) for data, _ in reward_rows])
        base_scale = float(np.mean(np.abs(base_rewards)))
        print(f"Base reward mean={base_rewards.mean():.5f}, mean|reward|={base_scale:.5f}")
        weight_summary = []
        for weight in args.candidate_weights:
            contributions = np.concatenate(
                [raw * weight * float(data["dt"]) for data, raw in reward_rows]
            )
            fraction = float(contributions.mean() / max(base_scale, 1e-12))
            row = {
                "weight": weight,
                "mean_contribution": float(contributions.mean()),
                "p95_contribution": float(np.quantile(contributions, 0.95)),
                "fraction_of_mean_abs_base_reward": fraction,
            }
            weight_summary.append(row)
            print(
                f"Correctness weight={weight:5.2f}: mean={row['mean_contribution']:.5f} "
                f"p95={row['p95_contribution']:.5f} base-fraction={fraction:.1%}"
            )
        eligible = [row for row in weight_summary if row["fraction_of_mean_abs_base_reward"] <= args.max_reward_fraction]
        recommendation = max(eligible, key=lambda row: row["weight"]) if eligible else min(weight_summary, key=lambda row: row["weight"])
        summary["weight_analysis"] = {
            "base_reward_mean": float(base_rewards.mean()),
            "base_reward_mean_abs": base_scale,
            "candidates": weight_summary,
            "recommended_max": recommendation,
        }
        print(
            f"Recommended upper-bound weight at <= {args.max_reward_fraction:.0%} base fraction: "
            f"{recommendation['weight']:.2f}"
        )
    else:
        print("No base_reward/dt sequences found; threshold analysis completed, weight analysis skipped.")

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Saved analysis to {args.output_json}")


if __name__ == "__main__":
    main()
