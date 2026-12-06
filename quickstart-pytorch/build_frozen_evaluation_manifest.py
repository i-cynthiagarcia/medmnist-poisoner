"""Build and validate the frozen final-evaluation model manifest."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = PROJECT_ROOT.parent
DEFAULT_OUTPUT = PROJECT_ROOT / "evaluation" / "manifest-v1.json"
AGGREGATIONS = ("FedAvg", "coordinate-wise median")
COHORTS = (
    ("label-flipping", "organamnist", range(42, 52), AGGREGATIONS,
     "results/defense/generation-v1/protocol-v3/run-2"),
    ("label-flipping", "organcmnist", range(42, 52), AGGREGATIONS,
     "results/defense/generation-v1/protocol-v8/run-1"),
    ("label-flipping", "organsmnist", range(42, 52), AGGREGATIONS,
     "results/defense/generation-v1/protocol-v8/run-2"),
    ("overlay", "organamnist", range(42, 47), ("FedAvg",),
     "results/poisoning/overlay/generation-v3/protocol-v1/run-1"),
    ("overlay", "organamnist", range(42, 47), ("coordinate-wise median",),
     "results/defense/generation-v2/protocol-v1/run-1"),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def lfs_object_ids() -> dict[str, str]:
    result = subprocess.run(
        ["git", "lfs", "ls-files", "--long"],
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return {
        line.split(" ", 2)[2]: line.split(" ", 2)[0]
        for line in result.stdout.splitlines()
    }


def attack_details(record: dict, family: str) -> tuple[str, dict]:
    configuration = record["configuration"]
    if family == "label-flipping":
        attack = configuration["label_flipping"]
        details = {
            "num_poisoned_clients": attack["num_poisoned_clients"],
            "poisoned_client_ids": sorted(attack["poisoned_client_ids"]),
            "fraction_of_source_labels_flipped_per_poisoned_client":
                attack["fraction_of_source_labels_flipped_per_poisoned_client"],
            "source_class_id": attack["source_class_id"],
            "target_class_id": attack["target_class_id"],
        }
    else:
        attack = configuration["overlay"]
        details = {
            "num_poisoned_clients": attack["num_poisoned_clients"],
            "poisoned_client_ids": sorted(attack["poisoned_client_ids"]),
            "fraction_of_images_modified_per_poisoned_client":
                attack["fraction_of_images_modified_per_poisoned_client"],
            "patch_location": attack["patch_location"],
            "patch_size_px": attack["patch_size_px"],
            "intensity": attack["intensity"],
            "labels_modified": attack["labels_modified"],
        }

    count = details["num_poisoned_clients"]
    if count == 0:
        if details["poisoned_client_ids"]:
            raise ValueError("Clean condition unexpectedly names poisoned clients.")
        return "clean", details
    if count != 4 or len(details["poisoned_client_ids"]) != count:
        raise ValueError(f"Expected four selected poisoned clients, got {count}.")
    if family == "label-flipping" and (
        details["fraction_of_source_labels_flipped_per_poisoned_client"] != 1.0
        or details["source_class_id"] != 4
        or details["target_class_id"] != 5
    ):
        raise ValueError("Attacked label-flipping settings differ from protocol.")
    if family == "overlay" and (
        details["fraction_of_images_modified_per_poisoned_client"] != 1.0
        or details["patch_location"] != "bottom_right_corner"
        or details["patch_size_px"] != 6
        or details["intensity"] != 1.0
        or details["labels_modified"]
    ):
        raise ValueError("Attacked overlay settings differ from protocol.")
    return "attacked", details


def entry_id(
    family: str, dataset: str, seed: int, aggregation: str, condition: str
) -> str:
    agg = "fedavg" if aggregation == "FedAvg" else "median"
    return f"{family}-{dataset}-seed-{seed}-{agg}-{condition}"


def build_manifest() -> dict:
    lfs_ids = lfs_object_ids()
    entries = []
    expected_keys = set()
    for family, dataset, seeds, aggregations, source in COHORTS:
        for seed in seeds:
            for aggregation in aggregations:
                for condition in ("clean", "attacked"):
                    expected_keys.add((family, dataset, seed, aggregation, condition))

        source_dir = PROJECT_ROOT / source
        record_paths = sorted(source_dir.rglob("seed-*.json"))
        expected_count = len(seeds) * len(aggregations) * 2
        if len(record_paths) != expected_count:
            raise ValueError(
                f"{source} has {len(record_paths)} records; expected {expected_count}."
            )

        for source_path in record_paths:
            record = json.loads(source_path.read_text())
            condition, settings = attack_details(record, family)
            if (
                record["dataset"] != dataset
                or record["seed"] not in seeds
                or record["aggregation"] not in aggregations
            ):
                raise ValueError(f"Unexpected run condition: {source_path}")
            config = record["configuration"]
            training = record["training_results"]
            rounds = {str(round_number): 20 for round_number in range(1, 6)}
            no_failures = {str(round_number): 0 for round_number in range(1, 6)}
            if (
                record["status"] != "completed"
                or config["clients"] != 20
                or config["federated_rounds"] != 5
                or not training["valid_run"]
                or training["received_results_by_round"] != rounds
                or training["client_failures_by_round"] != no_failures
                or not training["metrics_finite"]
                or not training["model_parameters_finite"]
                or "5" not in record["metrics"]["validation_by_round"]
                or "5" not in record["round_checkpoints"]
            ):
                raise ValueError(f"Run integrity check failed: {source_path}")

            model_value = record["model_artifact"]
            if not isinstance(model_value, str) or not model_value.startswith("models/"):
                raise ValueError(f"Invalid model_artifact in {source_path}.")
            model_path = (PROJECT_ROOT / model_value).resolve()
            if not model_path.is_relative_to((PROJECT_ROOT / "models").resolve()):
                raise ValueError(f"Model path escapes models/: {model_value}")
            if not model_path.is_file():
                raise FileNotFoundError(f"Missing final model: {model_path}")
            if model_path.read_bytes()[:64].startswith(
                b"version https://git-lfs.github.com/spec/v1"
            ):
                raise ValueError(f"Git LFS content is not fetched: {model_path}")

            digest = sha256_file(model_path)
            repository_path = model_path.relative_to(REPOSITORY_ROOT).as_posix()
            if lfs_ids.get(repository_path) != digest:
                raise ValueError(f"Git LFS SHA-256 mismatch: {repository_path}")
            entries.append({
                "entry_id": entry_id(
                    family, dataset, record["seed"], record["aggregation"], condition
                ),
                "experiment_family": family,
                "dataset": dataset,
                "seed": record["seed"],
                "aggregation": record["aggregation"],
                "condition": condition,
                "training_run_id": record["run_id"],
                "experiment": record["experiment"],
                "source_json": source_path.relative_to(PROJECT_ROOT).as_posix(),
                "final_model_path": model_path.relative_to(PROJECT_ROOT).as_posix(),
                "git_lfs_sha256": digest,
                "attack_settings": settings,
            })

    grouped = {}
    for entry in entries:
        key = tuple(entry[field] for field in (
            "experiment_family", "dataset", "seed", "aggregation", "condition"
        ))
        grouped.setdefault(key, []).append(entry)
    if set(grouped) != expected_keys:
        raise ValueError(
            f"Missing conditions: {sorted(expected_keys - set(grouped))}; "
            f"unexpected conditions: {sorted(set(grouped) - expected_keys)}."
        )
    duplicates = [key for key, items in grouped.items() if len(items) != 1]
    if duplicates:
        raise ValueError(f"Conditions occur more than once: {duplicates}")

    for family, dataset, seed, _, _ in expected_keys:
        fed = grouped[(family, dataset, seed, "FedAvg", "attacked")][0]
        median = grouped[
            (family, dataset, seed, "coordinate-wise median", "attacked")
        ][0]
        if fed["attack_settings"] != median["attack_settings"]:
            raise ValueError(f"Attack pair differs for {family}/{dataset}/seed-{seed}.")

    entries.sort(key=lambda item: (
        item["experiment_family"], item["dataset"], item["seed"],
        item["aggregation"] != "FedAvg", item["condition"] != "clean"
    ))
    return {
        "schema_version": 1,
        "evaluation_protocol": "protocol-v1",
        "path_root": "quickstart-pytorch",
        "entry_count": len(entries),
        "entries": entries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    manifest = build_manifest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(manifest['entries'])} verified models to {args.output}")


if __name__ == "__main__":
    main()
