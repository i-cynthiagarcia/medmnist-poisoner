import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from evaluate_frozen_checkpoints import compare_validation_metrics
from summarize_frozen_evaluation import load_results, summarize


class FrozenEvaluationTests(unittest.TestCase):
    def test_round_five_comparison_checks_counts_and_tolerates_float_noise(self):
        metrics = {
            "accuracy": 0.5,
            "loss": 0.75,
            "confusion_matrix": [[1, 1], [0, 2]],
            "per_class": {
                "a": {"precision": 1.0, "recall": 0.5, "f1": 2 / 3, "support": 2},
                "b": {"precision": 2 / 3, "recall": 1.0, "f1": 0.8, "support": 2},
            },
        }
        source = {
            "metrics": {
                "class_names": ["a", "b"],
                "validation_by_round": {"5": copy.deepcopy(metrics)},
            }
        }
        evaluated = {"class_names": ["a", "b"], "metrics": metrics}
        evaluated["metrics"]["loss"] += 4.7e-9
        compare_validation_metrics(evaluated, source, Path("run.json"))

        evaluated["metrics"]["confusion_matrix"][0] = [2, 0]
        with self.assertRaisesRegex(ValueError, "Confusion-matrix"):
            compare_validation_metrics(evaluated, source, Path("run.json"))

    def test_summary_pairs_within_seed_and_uses_positive_favors_median(self):
        entries = []
        results = {}
        for aggregation, condition, targeted, accuracy in (
            ("FedAvg", "clean", 1, 0.9),
            ("FedAvg", "attacked", 5, 0.7),
            ("coordinate-wise median", "clean", 2, 0.8),
            ("coordinate-wise median", "attacked", 3, 0.75),
        ):
            for family in ("label-flipping", "overlay"):
                entry_id = f"{family}-{aggregation}-{condition}"
                entries.append({
                    "entry_id": entry_id,
                    "experiment_family": family,
                    "dataset": "organamnist",
                    "seed": 42,
                    "aggregation": aggregation,
                    "condition": condition,
                })
                results[entry_id] = {
                    "class_names": ["kidney-left", "kidney-right"],
                    "metrics": {
                        "accuracy": accuracy,
                        "confusion_matrix": [[10 - targeted, targeted], [0, 10]],
                    },
                }
        _, means = summarize({"entries": entries}, results, "test")
        self.assertAlmostEqual(means[("label-flipping", "organamnist")], 30.0)
        self.assertAlmostEqual(means[("overlay", "organamnist")], 15.0)

    def test_summary_rejects_results_from_another_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entry = {"entry_id": "entry", "git_lfs_sha256": "abc"}
            manifest = {"entry_count": 1, "entries": [entry]}
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest))
            result = {
                "entry_id": "entry",
                "split": "val",
                "git_lfs_sha256": "abc",
                "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            }
            (root / "entry.json").write_text(json.dumps(result))
            self.assertEqual(len(load_results(manifest_path, root, "val")), 1)
            manifest_path.write_text(json.dumps(manifest, indent=2))
            with self.assertRaisesRegex(ValueError, "does not match manifest"):
                load_results(manifest_path, root, "val")


if __name__ == "__main__":
    unittest.main()
