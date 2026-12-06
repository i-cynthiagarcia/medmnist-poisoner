# Reproduce the final evaluation

The commands below use a macOS or Linux shell. The submitted experiment files are pinned at commit `74b29c2078b85d8574c1d9197e358b9f3bda633a`. Use the first procedure to reproduce the paper's paired test comparisons. Use the second to run model inference again.

## 1. Regenerate the paper's test results

You need Git and Python 3.10–3.13. This calculation uses Python's standard library and the 140 committed JSON result records.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --branch demo https://github.com/i-cynthiagarcia/medmnist-poisoner.git
cd medmnist-poisoner
GIT_LFS_SKIP_SMUDGE=1 git switch --detach 74b29c2078b85d8574c1d9197e358b9f3bda633a
cd quickstart-pytorch
python3 summarize_frozen_evaluation.py \
  --manifest evaluation/manifest-v1.json \
  --results-dir evaluation/final-test --split test \
  --output reproduced-test-summary.md
diff -u evaluation/final-test/summary.md reproduced-test-summary.md
```

An empty diff and exit status 0 mean that every row matches the published summary. The [reference summary](quickstart-pytorch/evaluation/final-test/summary.md) reports the following mean paired effects in percentage points. A positive value favors median aggregation.

| Comparison | Test result |
|---|---:|
| Label flipping, OrganAMNIST | +13.24 |
| Label flipping, OrganCMNIST | +6.13 |
| Label flipping, OrganSMNIST | +3.88 |
| Overlay, OrganAMNIST | +0.73 |

For label flipping, the effect measures how much smaller the rise in left-to-right kidney confusion was under median. For overlay, it measures how much better median preserved overall accuracy, relative to each method's clean control.

## 2. Independently score the 140 frozen models

Continue in `quickstart-pytorch/`. Install Git LFS for your system and use a supported interpreter (Python 3.12 shown). Internet access is needed to retrieve model weights and any missing MedMNIST datasets. The published scoring used CPU.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
git lfs install --local
weights=$(python -c 'import json; m=json.load(open("evaluation/manifest-v1.json")); print(",".join("quickstart-pytorch/"+e["final_model_path"] for e in m["entries"]))')
git -C .. lfs pull --include="$weights" --exclude="" origin
export CUDA_VISIBLE_DEVICES=""
repeat_dir=$(mktemp -d "$PWD/evaluation/reproduction.XXXXXX")
```

The manifest identifies the 140 final checkpoints and their SHA-256 hashes. The evaluator verifies each hash as it loads the model. First score the original validation images and compare predictions with the stored fifth-round records.

```bash
python evaluate_frozen_checkpoints.py --manifest evaluation/manifest-v1.json \
  --split val --verify-validation --output-dir "$repeat_dir/val" &&
python summarize_frozen_evaluation.py --manifest evaluation/manifest-v1.json \
  --results-dir "$repeat_dir/val" --split val --expect-validation-benchmarks \
  --output "$repeat_dir/val/summary.md"
```

Continue when the command succeeds and the summary confirms all four benchmarks: +17.82, +9.92, +7.93 and +2.19 pp in the order above. Then score the same checkpoints on the official test images.

```bash
python evaluate_frozen_checkpoints.py --manifest evaluation/manifest-v1.json \
  --split test --output-dir "$repeat_dir/test" &&
python summarize_frozen_evaluation.py --manifest evaluation/manifest-v1.json \
  --results-dir "$repeat_dir/test" --split test --output "$repeat_dir/test/summary.md" &&
diff -u evaluation/final-test/summary.md "$repeat_dir/test/summary.md"
```

An empty diff confirms agreement with the published test table. A Git LFS pointer error indicates that the model bytes still need to be fetched. For a validation mismatch, check the revision, dataset, device and dependency versions before interpreting the test metrics. Each fresh scoring attempt needs new output paths.

The [frozen protocol](quickstart-pytorch/evaluation/protocol-v1.md) defines the cohort, metric formulas and validation tolerances. For the original training settings and historical pilots, see the [training quickstart](quickstart-pytorch/README.md) and [defense comparisons](quickstart-pytorch/defense_results.md).
