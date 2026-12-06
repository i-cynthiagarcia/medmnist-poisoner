"""Summarize paired frozen-model evaluation results by seed."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


PROJECT_ROOT = Path(__file__).resolve().parent
EXPECTED_VALIDATION_BENCHMARKS = {
    ("label-flipping", "organamnist"): 17.82,
    ("label-flipping", "organcmnist"): 9.92,
    ("label-flipping", "organsmnist"): 7.93,
    ("overlay", "organamnist"): 2.19,
}


def metric_value(result: dict, key: str) -> float:
    """Read an overall metric from one evaluation result."""
    return float(result["metrics"][key])


def targeted_error(result: dict) -> float:
    """Return kidney-left examples classified as kidney-right, as a rate."""
    class_names = result["class_names"]
    source_index = class_names.index("kidney-left")
    target_index = class_names.index("kidney-right")
    matrix = result["metrics"]["confusion_matrix"]
    source_row = matrix[source_index]
    support = sum(source_row)
    if support <= 0:
        raise ValueError(
            f"No kidney-left examples in {result['entry_id']} evaluation."
        )
    return source_row[target_index] / support


def load_results(manifest_path: Path, results_dir: Path, split: str) -> dict:
    """Load exactly one output per manifest entry and verify its identity."""
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    results = {}
    for entry in manifest["entries"]:
        result_path = results_dir / f"{entry['entry_id']}.json"
        if not result_path.is_file():
            raise FileNotFoundError(f"Missing evaluation result: {result_path}")
        result = json.loads(result_path.read_text())
        if (
            result["entry_id"] != entry["entry_id"]
            or result["split"] != split
            or result["git_lfs_sha256"] != entry["git_lfs_sha256"]
            or result["manifest_sha256"] != manifest_sha256
        ):
            raise ValueError(f"Evaluation result does not match manifest: {result_path}")
        results[entry["entry_id"]] = result
    if len(results) != manifest["entry_count"]:
        raise ValueError("Evaluation result count does not match manifest.")
    return results


def summarize(manifest: dict, results: dict, split: str) -> tuple[str, dict]:
    """Build paired per-seed effect tables and unrounded mean effects."""
    grouped = {}
    for entry in manifest["entries"]:
        key = (
            entry["experiment_family"],
            entry["dataset"],
            entry["seed"],
            entry["aggregation"],
            entry["condition"],
        )
        grouped[key] = results[entry["entry_id"]]

    lines = [
        f"# Frozen-model evaluation summary ({split})",
        "",
        "Percentage-point differences are calculated from unrounded metric values.",
        "",
    ]
    means = {}

    for family, dataset in sorted(
        {
            (entry["experiment_family"], entry["dataset"])
            for entry in manifest["entries"]
        }
    ):
        seeds = sorted(
            entry["seed"]
            for entry in manifest["entries"]
            if entry["experiment_family"] == family
            and entry["dataset"] == dataset
            and entry["aggregation"] == "FedAvg"
            and entry["condition"] == "clean"
        )
        if family == "label-flipping":
            effects = []
            lines.extend(
                [
                    f"## Label flipping — {dataset}",
                    "",
                    "| Seed | FedAvg targeted-error increase (pp) | Median increase (pp) | FedAvg − median (pp) |",
                    "|---:|---:|---:|---:|",
                ]
            )
            for seed in seeds:
                fed_clean = targeted_error(
                    grouped[(family, dataset, seed, "FedAvg", "clean")]
                )
                fed_attacked = targeted_error(
                    grouped[(family, dataset, seed, "FedAvg", "attacked")]
                )
                med_clean = targeted_error(
                    grouped[(family, dataset, seed, "coordinate-wise median", "clean")]
                )
                med_attacked = targeted_error(
                    grouped[(family, dataset, seed, "coordinate-wise median", "attacked")]
                )
                fed_increase = (fed_attacked - fed_clean) * 100
                med_increase = (med_attacked - med_clean) * 100
                effect = fed_increase - med_increase
                effects.append(effect)
                lines.append(
                    f"| {seed} | {fed_increase:.2f} | {med_increase:.2f} | {effect:.2f} |"
                )
            average_effect = mean(effects)
            means[(family, dataset)] = average_effect
            lines.append(
                f"| **Mean** |  |  | **{average_effect:.2f}** |"
            )
        else:
            effects = []
            lines.extend(
                [
                    f"## Overlay — {dataset}",
                    "",
                    "| Seed | FedAvg accuracy change (pp) | Median change (pp) | Median − FedAvg (pp) |",
                    "|---:|---:|---:|---:|",
                ]
            )
            for seed in seeds:
                fed_clean = metric_value(
                    grouped[(family, dataset, seed, "FedAvg", "clean")],
                    "accuracy",
                )
                fed_attacked = metric_value(
                    grouped[(family, dataset, seed, "FedAvg", "attacked")],
                    "accuracy",
                )
                med_clean = metric_value(
                    grouped[
                        (family, dataset, seed, "coordinate-wise median", "clean")
                    ],
                    "accuracy",
                )
                med_attacked = metric_value(
                    grouped[
                        (family, dataset, seed, "coordinate-wise median", "attacked")
                    ],
                    "accuracy",
                )
                fed_change = (fed_attacked - fed_clean) * 100
                med_change = (med_attacked - med_clean) * 100
                effect = med_change - fed_change
                effects.append(effect)
                lines.append(
                    f"| {seed} | {fed_change:.2f} | {med_change:.2f} | {effect:.2f} |"
                )
            average_effect = mean(effects)
            means[(family, dataset)] = average_effect
            lines.append(
                f"| **Mean** |  |  | **{average_effect:.2f}** |"
            )
        lines.append("")

    if split == "val":
        lines.extend(
            [
                "## Frozen validation benchmark check",
                "",
                "| Comparison | Expected (pp) | Recomputed (pp) |",
                "|---|---:|---:|",
            ]
        )
        for key, expected in EXPECTED_VALIDATION_BENCHMARKS.items():
            actual = means.get(key)
            if actual is None:
                raise ValueError(f"Validation comparison missing: {key}")
            lines.append(f"| {key[0]} · {key[1]} | {expected:.2f} | {actual:.2f} |")
        lines.append("")
    return "\n".join(lines), means


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--expect-validation-benchmarks",
        action="store_true",
        help="Fail unless all four frozen validation means match within 0.0051 pp.",
    )
    args = parser.parse_args()
    if args.expect_validation_benchmarks and args.split != "val":
        parser.error("--expect-validation-benchmarks requires --split val.")

    manifest = json.loads(args.manifest.read_text())
    results = load_results(args.manifest, args.results_dir, args.split)
    report, means = summarize(manifest, results, args.split)
    if args.expect_validation_benchmarks:
        mismatches = {
            key: (expected, means.get(key))
            for key, expected in EXPECTED_VALIDATION_BENCHMARKS.items()
            if means.get(key) is None
            or not math.isclose(
                means[key], expected, rel_tol=0.0, abs_tol=0.0051
            )
        }
        if mismatches:
            raise ValueError(
                f"Frozen validation benchmarks did not reproduce: {mismatches}"
            )
        report += (
            "\nAll four validation benchmarks reproduced within 0.0051 pp.\n"
        )

    if args.output:
        args.output.write_text(report)
        print(f"Wrote paired evaluation summary to {args.output}")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
