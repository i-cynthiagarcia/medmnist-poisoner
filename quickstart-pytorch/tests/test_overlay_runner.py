import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class OverlayRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        script = Path(__file__).resolve().parents[1] / "run_overlay_experiments.sh"
        shutil.copy(script, self.root / script.name)
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        python = bin_dir / "python"
        python.write_text(
            f"#!/bin/sh\nexec {shlex.quote(sys.executable)} \"$@\"\n"
        )
        flwr = bin_dir / "flwr"
        flwr.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$FLWR_CALLS"\n')
        python.chmod(0o755)
        flwr.chmod(0o755)
        self.calls = self.root / "calls.txt"
        self.env = {
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "FLWR_CALLS": str(self.calls),
            "SEEDS": "42",
            "POISONED_CLIENT_COUNTS": "4",
            "PATCH_SIZES": "6",
            "INTENSITIES": "1.0",
        }
        for key in (
            "RESULTS_DIR",
            "MODELS_DIR",
            "GENERATION_ID",
            "PROTOCOL_ID",
            "EXECUTION_ID",
        ):
            self.env.pop(key, None)

    def run_script(self):
        return subprocess.run(
            ["bash", "run_overlay_experiments.sh", "organamnist"],
            cwd=self.root,
            env=self.env,
            text=True,
            capture_output=True,
        )

    def test_defaults_use_overlay_roots_and_next_execution(self):
        (self.root / "models/poisoning/overlay/generation-v3/protocol-v1/run-3").mkdir(
            parents=True
        )

        result = self.run_script()

        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls.read_text().splitlines()
        self.assertEqual(len(calls), 2)
        for call in calls:
            self.assertIn('results-dir="results/poisoning/overlay"', call)
            self.assertIn('models-dir="models/poisoning/overlay"', call)
            self.assertIn('execution-id="run-4"', call)
        self.assertIn('experiment-type="overlay"', calls[0])
        self.assertIn("poison-num-clients=0", calls[0])
        self.assertIn("poison-num-clients=4", calls[1])
        self.assertIn("overlay-patch-size=6", calls[1])
        self.assertIn("overlay-intensity=1.0", calls[1])
        self.assertTrue(
            (self.root / "results/poisoning/overlay/generation-v3/protocol-v1/run-4").is_dir()
        )

    def test_five_seed_sweep_produces_expected_call_count(self):
        self.env["SEEDS"] = "42 43 44 45 46"

        result = self.run_script()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.calls.read_text().splitlines()), 10)

    def test_custom_roots_are_used_directly_and_existing_execution_is_refused(self):
        self.env.update(
            RESULTS_DIR="custom-results",
            MODELS_DIR="custom-models",
            EXECUTION_ID="run-2",
        )

        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        for call in self.calls.read_text().splitlines():
            self.assertIn('results-dir="custom-results"', call)
            self.assertIn('models-dir="custom-models"', call)
            self.assertIn('execution-id="run-2"', call)

        result = self.run_script()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("output path already exists", result.stderr)
        self.assertEqual(len(self.calls.read_text().splitlines()), 2)

    def test_rejects_intensity_outside_valid_range(self):
        self.env["INTENSITIES"] = "1.5"

        result = self.run_script()

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("INTENSITIES values must be between -1.0 and 1.0", result.stderr)


if __name__ == "__main__":
    unittest.main()
