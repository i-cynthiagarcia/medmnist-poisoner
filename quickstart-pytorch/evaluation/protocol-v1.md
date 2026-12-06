# Frozen final evaluation protocol v1

This protocol evaluates the already-trained global model at the end of round
five. No training, poisoning, defense, or model selection is performed during
evaluation. The frozen cohort contains 140 models:

| Comparison | Seeds | Source records under `results/` | Models |
|---|---|---|---:|
| Label flipping · OrganAMNIST | 42–51 | `defense/generation-v1/protocol-v3/run-2/` | 40 |
| Label flipping · OrganCMNIST | 42–51 | `defense/generation-v1/protocol-v8/run-1/` | 40 |
| Label flipping · OrganSMNIST | 42–51 | `defense/generation-v1/protocol-v8/run-2/` | 40 |
| Overlay · OrganAMNIST · FedAvg clean and attacked | 42–46 | `poisoning/overlay/generation-v3/protocol-v1/run-1/` | 10 |
| Overlay · OrganAMNIST · median clean and attacked | 42–46 | `defense/generation-v2/protocol-v1/run-1/` | 10 |
| **Total** | | | **140** |

Within each dataset and seed, retain all four conditions: FedAvg clean,
FedAvg attacked, coordinate-wise median clean, and coordinate-wise median
attacked. The two overlay source rows form one paired 20-model comparison.
Every attacked FedAvg/median pair must have identical selected clients and
attack settings. The manifest builder rejects missing/duplicate conditions,
incomplete rounds, missing model files, and mismatched attack pairs.

The official `val` or `test` split is loaded with the project's existing
`load_centralized_dataset` preprocessing. Test evaluation uses the original,
correctly labeled images, without training-time label flips or overlays. The
evaluator loads the `model_artifact` recorded in each run JSON; it never
restarts Flower or updates the source training record. Each manifest entry pins
the model by its Git LFS SHA-256, which the evaluator verifies before loading.

For each model, retain per-image cross-entropy loss, overall accuracy,
class-ordered precision/recall/F1/support, and the confusion matrix (rows are
true classes; columns are predicted classes). For label flipping, targeted
error is the true kidney-left (class 4) row's kidney-right (class 5) count
divided by that row's support; kidney-left recall is its diagonal count divided
by the same support. Per seed, compute the attacked-minus-clean targeted-error
increase for each aggregation, then report **FedAvg increase minus median
increase**. For overlay, compute attacked-minus-clean accuracy per aggregation
and seed, then report **median change minus FedAvg change**. Positive values
favor median in both comparisons. Calculate differences before rounding, keep
per-seed results, and summarize each dataset/family separately.

Before any test evaluation, run the full manifest on validation and compare
every output with `metrics.validation_by_round["5"]` in its source JSON.
Class order, per-class support, and confusion counts must match exactly;
accuracy, loss, and derived per-class metrics must match with relative and
absolute tolerance `1e-7` to allow small floating-point differences between
evaluation environments. The paired validation summary must reproduce the
existing findings, using this protocol's positive-favors-median sign:
**+17.82 pp** (OrganAMNIST label flipping), **+9.92 pp** (OrganCMNIST label
flipping), **+7.93 pp** (OrganSMNIST label flipping), and **+2.19 pp**
(OrganAMNIST overlay). Investigate any mismatch before opening test results.

The completed validation rehearsal is saved in `rehearsal-val/`. To repeat the rehearsal using the committed
manifest from `quickstart-pytorch/`, use a new output
directory:

```bash
python evaluate_frozen_checkpoints.py \
  --manifest evaluation/manifest-v1.json \
  --split val \
  --verify-validation \
  --output-dir evaluation/rehearsal-val-repeat
python summarize_frozen_evaluation.py \
  --manifest evaluation/manifest-v1.json \
  --results-dir evaluation/rehearsal-val-repeat \
  --split val \
  --expect-validation-benchmarks \
  --output evaluation/rehearsal-val-repeat/summary.md
```

After validation passes, score the same manifest on test in a fresh directory. The published reference is in `evaluation/final-test/`.

```bash
python evaluate_frozen_checkpoints.py \
  --manifest evaluation/manifest-v1.json \
  --split test \
  --output-dir evaluation/final-test-repeat
python summarize_frozen_evaluation.py \
  --manifest evaluation/manifest-v1.json \
  --results-dir evaluation/final-test-repeat \
  --split test \
  --output evaluation/final-test-repeat/summary.md
```

Do not select or retune models from test results. Keep evaluation output
separate from the original training JSONs.
