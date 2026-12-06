"""Evaluate saved federated model artifacts without starting a training run."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import torch
from flwr.app import MetricRecord

from pytorchexample.shared.data import get_class_names, load_centralized_dataset
from pytorchexample.shared.metrics import serialize_evaluation_metrics
from pytorchexample.shared.model import Net
from pytorchexample.shared.training import evaluate


PROJECT_ROOT = Path(__file__).resolve().parent
METRIC_TOLERANCE = 1e-7


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_project_path(value: str, label: str) -> Path:
    path = (PROJECT_ROOT / value).resolve()
    if not path.is_relative_to(PROJECT_ROOT):
        raise ValueError(f"{label} escapes the project directory: {value}")
    return path


def compare_validation_metrics(
    evaluated: dict, source_record: dict, source_path: Path
) -> None:
    expected = source_record["metrics"]["validation_by_round"]["5"]
    class_names = source_record["metrics"]["class_names"]
    if evaluated["class_names"] != class_names:
        raise ValueError(f"Class order differs from {source_path}.")
    actual_metrics = evaluated["metrics"]
    if actual_metrics["confusion_matrix"] != expected["confusion_matrix"]:
        raise ValueError(f"Confusion-matrix counts differ from {source_path}.")
    actual_per_class = actual_metrics["per_class"]
    expected_per_class = expected["per_class"]
    if list(actual_per_class) != class_names or list(expected_per_class) != class_names:
        raise ValueError(f"Per-class metric order differs from {source_path}.")
    for class_name in class_names:
        expected_class = expected_per_class[class_name]
        actual_class = actual_per_class[class_name]
        if actual_class["support"] != expected_class["support"]:
            raise ValueError(f"Class support differs for {class_name}: {source_path}")
        for metric in ("precision", "recall", "f1"):
            if not math.isclose(
                actual_class[metric],
                expected_class[metric],
                rel_tol=METRIC_TOLERANCE,
                abs_tol=METRIC_TOLERANCE,
            ):
                raise ValueError(f"{metric} differs for {class_name}: {source_path}")
    for metric in ("accuracy", "loss"):
        if not math.isclose(
            actual_metrics[metric],
            expected[metric],
            rel_tol=METRIC_TOLERANCE,
            abs_tol=METRIC_TOLERANCE,
        ):
            raise ValueError(
                f"{metric} differs from round-five metrics in {source_path}: "
                f"{actual_metrics[metric]} vs {expected[metric]}."
            )


def evaluate_manifest(
    manifest_path: Path, split: str, verify_validation: bool
) -> list[dict]:
    manifest_path = manifest_path.resolve()
    manifest = json.loads(manifest_path.read_text())
    entries = manifest.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Manifest must contain a non-empty entries array.")
    if manifest.get("entry_count") != len(entries):
        raise ValueError("Manifest entry_count does not match entries.")
    if verify_validation and split != "val":
        raise ValueError("--verify-validation requires --split val.")
    identifiers = [entry.get("entry_id") for entry in entries]
    if any(not isinstance(value, str) for value in identifiers):
        raise ValueError("Every manifest entry must have a string entry_id.")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Manifest entry IDs must be unique.")

    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    loaders = {}
    results = []
    for entry in entries:
        if not re.fullmatch(r"[a-z0-9-]+", entry["entry_id"]):
            raise ValueError(f"Invalid entry_id: {entry['entry_id']!r}")
        model_path = resolve_project_path(entry["final_model_path"], "Model path")
        with model_path.open("rb") as model_file:
            if model_file.read(64).startswith(
                b"version https://git-lfs.github.com/spec/v1"
            ):
                raise ValueError(f"Git LFS content is not fetched: {model_path}")
        digest = sha256_file(model_path)
        if digest != entry["git_lfs_sha256"]:
            raise ValueError(f"Model SHA-256 mismatch: {entry['entry_id']}")

        loader_key = (entry["dataset"], split)
        if loader_key not in loaders:
            loaders[loader_key] = load_centralized_dataset(split, entry["dataset"])
        loader = loaders[loader_key]
        class_names = get_class_names(entry["dataset"])
        model = Net()
        state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        metrics = serialize_evaluation_metrics(
            MetricRecord(evaluate(model, loader, device, entry["dataset"])),
            class_names,
        )
        example_count = len(loader.dataset)
        if sum(item["support"] for item in metrics["per_class"].values()) != example_count:
            raise ValueError(f"Class supports do not sum to examples: {entry['entry_id']}")
        result = {
            "entry_id": entry["entry_id"],
            "experiment_family": entry["experiment_family"],
            "dataset": entry["dataset"],
            "seed": entry["seed"],
            "aggregation": entry["aggregation"],
            "condition": entry["condition"],
            "training_run_id": entry["training_run_id"],
            "source_json": entry["source_json"],
            "final_model_path": entry["final_model_path"],
            "git_lfs_sha256": digest,
            "evaluation_protocol": manifest["evaluation_protocol"],
            "manifest_sha256": manifest_sha256,
            "split": split,
            "example_count": example_count,
            "evaluation_device": str(device),
            "loss_aggregation": "per_image",
            "class_names": class_names,
            "confusion_matrix_axes": {
                "rows": "true_class",
                "columns": "predicted_class",
            },
            "metrics": metrics,
        }
        if verify_validation:
            source_path = resolve_project_path(entry["source_json"], "Source JSON path")
            source_record = json.loads(source_path.read_text())
            compare_validation_metrics(result, source_record, source_path)
        results.append(result)
        del model
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--verify-validation",
        action="store_true",
        help="Compare validation results with round-five source metrics.",
    )
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.output_dir}")
    results = evaluate_manifest(args.manifest, args.split, args.verify_validation)
    args.output_dir.mkdir(parents=True)
    for result in results:
        (args.output_dir / f"{result['entry_id']}.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
    note = " Round-five metrics matched." if args.verify_validation else ""
    print(f"Evaluated {len(results)} frozen models on {args.split}.{note}")


if __name__ == "__main__":
    main()
