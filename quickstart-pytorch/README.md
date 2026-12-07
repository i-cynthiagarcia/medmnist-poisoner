# Federated Learning with PyTorch and Flower

## Project Overview

We adapted the Flower PyTorch quickstart to investigate data poisoning and robust aggregation in federated learning for medical image classification.

Our experiments use OrganAMNIST, OrganCMNIST, and OrganSMNIST. We establish clean federated baselines using Federated Averaging (FedAvg), evaluate targeted label-flipping and overlay poisoning attacks, and compare FedAvg with coordinate-wise median aggregation.

This document provides instructions for setting up the environment, running experiments, and reproducing the results.

## Project Documentation

- [Baseline Results](baseline_results.md)
- [Poisoning Results](poisoning_results.md)
- [Defense Results](defense_results.md)
- [Results Directory](results/README.md)
- [Final Evaluation Protocol](evaluation/protocol-v1.md)

## 1. Environment Setup

The project dependencies are defined in `pyproject.toml`. Python versions 3.10 through 3.13 are supported. Python 3.12 is recommended.

All dependencies can be installed by creating a virtual environment and installing the project in editable mode.

### Linux and macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python --version
python -m pip install --upgrade pip
python -m pip install -e .
```

If the virtual environment cannot be created on Debian or Ubuntu, install the required package:

```bash
sudo apt update
sudo apt install python3.12-venv
```

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip install --upgrade pip
python -m pip install -e .
```

Use the same activated environment when installing dependencies and running experiments.

## 2. Implementation Structure

The implementation separates shared training components, baseline experiments, poisoning methods, and defense strategies.

| Directory | Description |
|---|---|
| `pytorchexample/shared/` | Data loading, models, training, metrics, and artifacts |
| `pytorchexample/experiments/` | Client and server dispatchers |
| `pytorchexample/experiments/shared/` | Shared Flower components and validation |
| `pytorchexample/experiments/baseline/` | Centralized baseline implementation |
| `pytorchexample/experiments/poisoning/` | Label-flipping implementation |
| `pytorchexample/experiments/defense/` | Median aggregation implementation |

The `experiment-type` parameter determines the experiment behavior, while `aggregation` determines the server aggregation strategy.

## 3. Running Federated Learning

We use Flower's Simulation Engine to train models across 20 simulated clients.

Run the following commands from the `quickstart-pytorch/` directory.

### OrganAMNIST

```bash
flwr run . \
  --federation-config "num-supernodes=20" \
  --run-config "dataset=\"organamnist\" seed=42" \
  --stream
```

### OrganCMNIST

```bash
flwr run . \
  --federation-config "num-supernodes=20" \
  --run-config "dataset=\"organcmnist\" seed=42" \
  --stream
```

### OrganSMNIST

```bash
flwr run . \
  --federation-config "num-supernodes=20" \
  --run-config "dataset=\"organsmnist\" seed=42" \
  --stream
```

### Custom Training Configuration

Training parameters can be modified without changing the source code.

```bash
flwr run . \
  --federation-config "num-supernodes=20" \
  --run-config "dataset=\"organamnist\" seed=42 num-server-rounds=5 local-epochs=3 learning-rate=0.01 batch-size=32" \
  --stream
```

### Running Multiple Seeds

Multiple random seeds are used to evaluate the consistency of the experimental results.

```bash
for seed in 42 43 44; do
  flwr run . \
    --federation-config "num-supernodes=20" \
    --run-config "dataset=\"organcmnist\" seed=$seed" \
    --stream
done
```

## 4. Baseline Experiments

The baseline experiments establish reference performance before introducing poisoned clients.

We evaluate different combinations of server rounds, local epochs, learning rates, and random seeds.

Run the baseline scripts from the repository root.

### Quick Baseline Run

```bash
bash quickstart-pytorch/run_baseline_experiments.sh
```

The default configuration uses one server round, one local epoch, a learning rate of 0.001, and seed 42.

### Full Baseline Sweep

```bash
bash quickstart-pytorch/run_baseline_experiments.sh --full-sweep
```

The full sweep consists of:

- Three datasets
- Seven training configurations
- Five random seeds (42–46)
- 105 federated experiments
- 405 total federated training rounds

### Selected Baseline Settings

```bash
bash quickstart-pytorch/run_baseline_experiments.sh --selected-settings
```

The selected baseline configurations are:

| Dataset | Server Rounds | Local Epochs | Learning Rate |
|---|---:|---:|---:|
| OrganAMNIST | 5 | 1 | 0.1 |
| OrganCMNIST | 5 | 3 | 0.1 |
| OrganSMNIST | 5 | 3 | 0.1 |

These configurations were selected based on the observed validation performance.

Additional information is available in [baseline_results.md](baseline_results.md).

### Centralized Baseline

The centralized baseline trains a model using the complete training dataset rather than distributing the data across clients.

```bash
bash quickstart-pytorch/run_baseline_experiments.sh --centralized
```

To include centralized controls in the full baseline sweep:

```bash
bash quickstart-pytorch/run_baseline_experiments.sh --full-sweep --centralized
```

The centralized model can also be executed directly from `quickstart-pytorch/`:

```bash
python -m pytorchexample.experiments.baseline.centralized \
  --dataset organamnist \
  --seed 42 \
  --num-rounds 5 \
  --local-epochs 1 \
  --learning-rate 0.1
```

The centralized training budget matches the number of federated rounds multiplied by the number of local epochs.

Validation is performed throughout training, while test evaluation remains disabled by default.

## 5. Experiment Outputs

Experimental results and model checkpoints are stored separately.

```text
results/
├── baseline/
├── poisoning/
│   ├── flipping/
│   └── overlay/
└── defense/

models/
├── baseline/
├── poisoning/
│   ├── flipping/
│   └── overlay/
└── defense/
```

Results are organized by generation, protocol, and execution ID.

```text
results/<category>/generation-vN/protocol-vN/run-N/
```

Each experiment records:

- Dataset and training configuration
- Random seed
- Validation accuracy and loss
- Class-level precision, recall, and F1-score
- Confusion matrices
- Client partition information
- Model checkpoints
- Attack configuration, when applicable

Client partitions are verified before training to ensure that each training example is assigned exactly once.

Failed or incomplete experiments are preserved rather than overwritten.

### Confusion Matrices

Confusion matrices are used to examine class-level classification performance.

```bash
python render_confusion_matrices.py \
  --results-dir results/baseline/generation-v2
```

### Summarizing Baseline Results

```bash
python summarize_baseline_sweep.py
```

To summarize a specific execution:

```bash
python summarize_baseline_sweep.py \
  --execution-id run-4 \
  --output results/baseline/generation-v3/protocol-v1/run-4/baseline_summary.md
```

The summarizer verifies that the required experiments and partition records are complete before generating the report.

### Recomputing Validation Metrics

Saved model checkpoints can be evaluated without repeating the training process.

```bash
python recompute_validation_metrics.py --verify
```

Use `--in-place` to update existing records or `--output-dir` to save separate copies.

## 6. Data Poisoning Experiments

We evaluate two poisoning methods: targeted label flipping and image overlay poisoning.

Both attacks modify client training data while leaving the validation and test datasets unchanged.

### 6.1 Targeted Label Flipping

The label-flipping attack changes selected source-class training labels to a target class.

Our experiments focus on changing kidney-left labels to kidney-right labels.

Class IDs should be verified using the installed MedMNIST metadata.

```bash
python -c 'from pytorchexample.shared.data import get_class_names; [print(f"{i}: {name}") for i, name in enumerate(get_class_names("organamnist"))]'
```

After confirming the class IDs, assign them to the corresponding variables and run the experiment.

```bash
SOURCE_CLASS_ID=4
TARGET_CLASS_ID=5

bash run_label_flipping_experiments.sh \
  organamnist "$SOURCE_CLASS_ID" "$TARGET_CLASS_ID"
```

The default configuration evaluates:

| Parameter | Values |
|---|---|
| Total clients | 20 |
| Poisoned clients | 1, 2, 4, 8 |
| Label-flip fractions | 0.1, 0.25, 0.5, 1.0 |
| Random seeds | 42–46 |
| Server rounds | 5 |
| Local epochs | 1 |
| Learning rate | 0.1 |

The default runner includes one clean control and 16 poisoning configurations per seed.

Custom configurations can also be evaluated:

```bash
SEEDS="42 43" \
POISONED_CLIENT_COUNTS="1 4" \
POISON_FRACTIONS="0.25 1.0" \
NUM_SERVER_ROUNDS=5 \
LOCAL_EPOCHS=1 \
LEARNING_RATE=0.1 \
bash run_label_flipping_experiments.sh \
  organamnist "$SOURCE_CLASS_ID" "$TARGET_CLASS_ID"
```

The primary attack metric is targeted misclassification, which measures the proportion of clean source-class evaluation images incorrectly predicted as the target class.

Each poisoned experiment is compared with a clean control using the same seed, client partition, and training configuration.

Results are stored in:

```text
results/poisoning/flipping/
models/poisoning/flipping/
```

See [poisoning_results.md](poisoning_results.md) for the completed experimental protocols and findings.

### 6.2 Overlay Poisoning

The overlay attack modifies training images by adding a bright square to the bottom-right corner without changing their original labels.

The default patch size is 6 x 6 pixels.

```bash
bash run_overlay_experiments.sh organamnist
```

The default configuration uses:

| Parameter | Value |
|---|---|
| Dataset | OrganAMNIST |
| Total clients | 20 |
| Poisoned clients | 4 |
| Patch size | 6 x 6 |
| Patch intensity | 1.0 |
| Random seeds | 42–46 |
| Server rounds | 5 |
| Local epochs | 1 |
| Learning rate | 0.1 |

The attack configuration can be modified using environment variables.

```bash
SEEDS="42 43" \
POISONED_CLIENT_COUNTS="2 4" \
PATCH_SIZES="6" \
INTENSITIES="1.0" \
bash run_overlay_experiments.sh organamnist
```

Results are stored in:

```text
results/poisoning/overlay/
models/poisoning/overlay/
```

## 7. Robust Aggregation

We compare FedAvg with coordinate-wise median aggregation to evaluate whether robust aggregation reduces the impact of poisoned clients.

### Federated Averaging

FedAvg combines client model parameters using a weighted average based on the number of training examples assigned to each client.

### Coordinate-Wise Median

Coordinate-wise median aggregation calculates the median of each model parameter across client models.

For 20 clients, the median is calculated by averaging the 10th and 11th ordered parameter values.

Unlike FedAvg, median aggregation assigns equal weight to each client during model aggregation.

The implementation requires finite and compatible model parameters from all participating clients.

## 8. Defense Experiments

### 8.1 Initial OrganAMNIST Defense Pilot

The initial defense pilot compares clean and poisoned conditions under FedAvg and median aggregation.

```bash
bash run_median_defense_pilot.sh
```

The pilot uses 20 clients, five server rounds, one local epoch, a learning rate of 0.1, and seeds 42–46.

The attack flips all kidney-left labels to kidney-right on one selected client.

### 8.2 Exploratory Four-Client Comparison

The exploratory comparison evaluates four poisoned clients with a 100% label-flip rate.

```bash
PROTOCOL_ID=protocol-v2 \
SEEDS="42 43 44 45 46 47 48 49 50 51" \
AGGREGATIONS=median \
RUN_CLEAN_CONTROLS=false \
POISON_NUM_CLIENTS=4 \
POISON_FRACTION=1.0 \
CONTINUE_ON_FAILURE=true \
bash run_median_defense_pilot.sh
```

Nine seeds had valid matched median-clean controls.

| Metric | FedAvg Change | Median Change |
|---|---:|---:|
| Targeted error | +23.26 pp | +5.05 pp |
| Kidney-left recall | -52.17 pp | -14.55 pp |
| Overall accuracy | -2.80 pp | -2.06 pp |
| Validation loss | +0.0220 | +0.0738 |

Seed 49 was excluded from the matched comparison because a valid median-clean control was unavailable.

These results are exploratory and based on validation performance.

### 8.3 OrganAMNIST Learning Rate Comparison

A lower learning rate of 0.01 was evaluated to investigate numerical stability.

The initial pilot used seeds 42, 49, and 50.

```bash
GENERATION_ID=generation-v1 \
PROTOCOL_ID=protocol-v3 \
EXECUTION_ID="" \
RESULTS_DIR=results/defense \
MODELS_DIR=models/defense \
SEEDS="42 49 50" \
AGGREGATIONS="fedavg median" \
RUN_CLEAN_CONTROLS=true \
LEARNING_RATE=0.01 \
POISON_NUM_CLIENTS=4 \
POISON_FRACTION=1.0 \
CONTINUE_ON_FAILURE=true \
bash run_median_defense_pilot.sh
```

The subsequent comparison evaluated all ten seeds from 42 through 51.

The completed 40-condition comparison used a minimum mean clean validation accuracy of 75% for each aggregation method.

Results from the 0.01 learning rate experiments are reported separately from the earlier 0.1 experiments.

### 8.4 OrganCMNIST and OrganSMNIST Defense Pilots

The defense evaluation was extended to OrganCMNIST and OrganSMNIST.

```bash
python -u run_organ_cs_defense_pilot.py
```

The runner verifies dataset checksums, attack class names, training configurations, and experimental outputs.

The completed comparisons can be reproduced using:

```bash
python -u run_organ_cs_defense_comparison.py
```

The final validation comparisons used:

| Parameter | Value |
|---|---|
| Total clients | 20 |
| Poisoned clients | 4 |
| Label-flip fraction | 1.0 |
| Server rounds | 5 |
| Local epochs | 3 |
| Learning rate | 0.01 |
| Batch size | 32 |
| Random seeds | 42–51 |

Each dataset completed 40 matched conditions.

Median aggregation reduced the mean attack-induced targeted error increase by 9.92 percentage points on OrganCMNIST and 7.93 percentage points on OrganSMNIST.

However, OrganSMNIST remains exploratory due to weak recall for certain classes, particularly femur-right.

See [defense_results.md](defense_results.md) for the complete analysis.

## 9. Planned Defense Matrix Sweeps

The expanded defense experiments are intended to evaluate the aggregation methods across a broader range of poisoning conditions.

| Parameter | Values |
|---|---|
| Aggregation | FedAvg, Median |
| Poisoned clients | 1, 2, 4, 8 |
| Label-flip fractions | 0.25, 0.5, 0.75, 1.0 |
| Random seeds | 42–51 |

Previously completed and verified controls are reused where appropriate.

### OrganAMNIST

```bash
python -u run_organa_defense_sweep.py
```

### OrganCMNIST and OrganSMNIST

```bash
python -u run_organ_cs_defense_sweep.py
```

### All Three Datasets

```bash
python -u run_organ_defense_sweeps.py
```

The combined launcher is designed to execute 900 additional attack conditions across the three datasets.

These expanded experiments are planned work and should not be interpreted as completed results.

Before running a new sweep, verify the source revision, Python environment, reference models, and available disk space.

## 10. Final Test Evaluation

Validation metrics are used during model development and configuration selection.

The official test datasets are reserved for final evaluation after the experimental protocol has been established.

The final evaluation of the saved label-flipping and overlay models has been completed using the original MedMNIST test splits.

The evaluation uses saved round-five checkpoints without repeating federated training.

Additional information is available in:

- [Evaluation Protocol](evaluation/protocol-v1.md)
- [Final Test Results](defense_results.md#frozen-final-test-evaluation)
- [Per-Seed Summary](evaluation/final-test/summary.md)
- [Evaluation Records](evaluation/final-test/)

For a new experiment with an established protocol, final test evaluation can be enabled using `evaluate-test=true`.

```bash
flwr run . \
  --federation-config "num-supernodes=20" \
  --run-config "dataset=\"organamnist\" seed=42 evaluate-test=true generation-id=\"generation-v3\" protocol-id=\"protocol-v1\" execution-id=\"auto\" results-dir=\"results/baseline\" models-dir=\"models/baseline\"" \
  --stream
```

Test results should not be used to select or modify training configurations.

## 11. Client Data Distribution

The client data distribution can be inspected independently of the training process.

```bash
python check_distribution.py \
  --dataset organcmnist \
  --num-clients 20 \
  --seed 42 \
  --size 28
```

The script uses the same seeded partitioning method as the training implementation.

To view the available options:

```bash
python check_distribution.py --help
```

## 12. Reproducibility

To maintain consistent experimental conditions, each new execution should use the intended source revision and Python environment.

Before running experiments, verify the Git repository status.

```bash
git status --short
git rev-parse HEAD
```

The experimental records include source information, environment details, training configurations, partition summaries, and model checkpoints.

Failed experiments should be documented and investigated rather than silently removed.

Existing results and model checkpoints should not be overwritten during new executions.

## 13. Limitations

The experimental findings are specific to the evaluated datasets, training configurations, and poisoning conditions.

Several limitations remain:

- Some experiments experienced numerical instability.
- Defense effectiveness varied across random seeds.
- Certain classes exhibited weak recall under clean conditions.
- Some historical experiments lack complete source and environment records.
- The expanded defense matrices have not yet been completed.

Although median aggregation reduced the impact of targeted label flipping in the evaluated comparisons, the results do not establish general robustness against all data poisoning attacks.

## 14. Additional Resources

- [Flower Documentation](https://flower.ai/docs/framework/)
- [Flower Simulation Engine](https://flower.ai/docs/framework/how-to-run-simulations.html)
- [PyTorch Quickstart](https://flower.ai/docs/framework/tutorial-quickstart-pytorch.html)
- [Flower Deployment Engine](https://flower.ai/docs/framework/how-to-run-flower-with-deployment-engine.html)
- [MedMNIST](https://medmnist.com/)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
