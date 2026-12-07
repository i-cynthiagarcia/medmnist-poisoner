
# MedMNIST Poisoner

## Data Poisoning and Robust Aggregation in Federated Learning

**Course:** CSCI 6330

**Team Members:**
- Gabby Gutierrez
- Norma Escalante
- Cynthia Garcia
- Stephanie Garcia

## Project Overview

Federated learning (FL) allows multiple clients to collaboratively train a global model without directly sharing their local data. Although this approach helps maintain data privacy, its decentralized structure makes it vulnerable to data poisoning attacks.

The objective of this project is to investigate the effects of data poisoning on federated learning for medical image classification. We use MedMNIST, PyTorch, and the Flower framework to establish clean federated baselines, introduce poisoned clients, and evaluate the effectiveness of robust aggregation methods.

Our experiments focus on targeted label-flipping and overlay poisoning attacks. We compare Federated Averaging (FedAvg) with coordinate-wise median aggregation to determine whether median aggregation reduces the impact of poisoned clients on global model performance.

## Research Questions

1. How does data poisoning affect global model performance as the number of poisoned clients and the poisoning intensity increase?
2. How do different poisoning methods, such as label flipping and image overlays, affect model performance?
3. Can robust aggregation reduce the impact of data poisoning compared to standard FedAvg?
4. How consistent are the observed defense results across different medical imaging datasets and random seeds?

## Datasets

We use [MedMNIST v2](https://medmnist.com), a collection of lightweight biomedical image classification datasets.

### Datasets Used

| Dataset | Image Type | Number of Classes |
|---|---|---:|
| OrganAMNIST | Axial abdominal CT | 11 |
| OrganCMNIST | Coronal abdominal CT | 11 |
| OrganSMNIST | Sagittal abdominal CT | 11 |

The three Organ datasets are used to evaluate baseline performance, poisoning attacks, and robust aggregation.

BreastMNIST and TissueMNIST were also considered for potential future experiments involving different dataset sizes and medical imaging modalities.

## Tools and Frameworks

- Python
- PyTorch
- Flower
- MedMNIST
- NumPy
- SciPy

## Methodology

### 1. Centralized Baseline

A convolutional neural network (CNN) is trained on the complete training dataset. The centralized model provides a reference for evaluating federated learning performance.

### 2. Clean Federated Baseline

The training dataset is uniformly partitioned across 20 simulated clients. Each client trains a local model, and the server combines the client updates using FedAvg.

Multiple training configurations and random seeds are evaluated to identify suitable baseline settings for each dataset.

### 3. Data Poisoning

We introduce poisoned clients into the federated learning environment to evaluate their impact on the global model.

Two poisoning methods are evaluated:

- **Label flipping:** Selected kidney-left labels are changed to kidney-right labels during local training.
- **Overlay poisoning:** A bright 6 x 6 pixel patch is applied to training images belonging to selected poisoned clients without modifying their labels.

The label-flipping experiments evaluate different numbers of poisoned clients and different poisoning intensities.

### 4. Robust Aggregation

Coordinate-wise median aggregation is evaluated as a defense against data poisoning.

Unlike FedAvg, which computes a weighted average of client updates, coordinate-wise median aggregation selects the median value for each model parameter across client updates.

Clean and poisoned conditions are compared under both aggregation methods using matched random seeds.

## Experimental Results

### Clean Federated Baseline

A total of 105 federated baseline experiments were completed across the three Organ datasets.

Seven training configurations were evaluated using five random seeds per dataset.

The best observed configurations based on mean validation accuracy are shown below.

| Dataset | Server Rounds | Local Epochs | Learning Rate | Validation Accuracy |
|---|---:|---:|---:|---:|
| OrganAMNIST | 5 | 1 | 0.1 | 79.96% |
| OrganCMNIST | 5 | 3 | 0.1 | 87.61% |
| OrganSMNIST | 5 | 3 | 0.1 | 70.48% |

These configurations represent the best observed results among the tested settings rather than globally optimal training configurations.

Additional baseline results are available in [baseline_results.md](quickstart-pytorch/baseline_results.md).

### Label-Flipping Experiments

Five experimental protocols were developed to evaluate the effects of targeted label flipping.

| Protocol | Description |
|---|---|
| Protocol v1 | Single-client attacks with a 100% label-flip rate |
| Protocol v2 | Label-flipping intensity sweep using one poisoned client |
| Protocol v3 | OrganAMNIST experiments varying attacker count and flip rate |
| Protocol v4 | Stability experiments on OrganCMNIST and OrganSMNIST |
| Protocol v5 | Full factorial experiments on OrganCMNIST and OrganSMNIST |

The factorial experiments evaluate:

- Poisoned clients: 1, 2, 4, and 8
- Label-flip rates: 25%, 50%, 75%, and 100%
- Random seeds: 42–51

The poisoning experiment archive contains 659 run records and 660 partition manifests, including clean controls, repeated runs, and partial attempts.

Across the three primary factorial matrices, 507 unique condition-seed combinations were valid.

| Dataset | Valid Conditions |
|---|---:|
| OrganAMNIST | 167 |
| OrganCMNIST | 170 |
| OrganSMNIST | 170 |
| **Total** | **507** |

Three OrganAMNIST conditions were excluded due to numerical instability that persisted during repeated runs.

Detailed attack configurations and results are available in [poisoning_results.md](quickstart-pytorch/poisoning_results.md).

### Overlay Poisoning

The overlay attack was evaluated on OrganAMNIST using four poisoned clients out of 20.

A 6 x 6 pixel patch was applied to training images from the selected clients. Unlike label flipping, this attack did not modify the original class labels.

The experiment was conducted using five random seeds (42–46).

Under FedAvg, the attack resulted in a mean validation accuracy decrease of 3.52 percentage points.

### Defense Evaluation

Coordinate-wise median aggregation was compared with FedAvg under matched clean and poisoned conditions.

The validation results showed that median aggregation reduced the mean attack-induced targeted error across all three Organ datasets.

| Dataset | Reduction in Targeted Error Increase |
|---|---:|
| OrganAMNIST | 17.82 pp |
| OrganCMNIST | 9.92 pp |
| OrganSMNIST | 7.93 pp |

For overlay poisoning on OrganAMNIST, median aggregation preserved an additional 2.19 percentage points of mean validation accuracy compared to FedAvg.

Although median aggregation improved the average results, its effectiveness varied across individual seeds.

These findings are based on the specified validation experiments and should not be interpreted as evidence of robustness against every poisoning configuration.

## Final Test Evaluation

The final evaluation was completed using 140 saved models from the fifth federated training round.

All models were evaluated on the original, correctly labeled MedMNIST test splits. No label flipping or image overlays were applied during test evaluation.

The comparison includes clean and poisoned models trained using FedAvg and coordinate-wise median aggregation.

| Attack | Dataset | Seeds | Mean Paired Effect Favoring Median |
|---|---|---|---:|
| Label flipping | OrganAMNIST | 42–51 | +13.24 pp |
| Label flipping | OrganCMNIST | 42–51 | +6.13 pp |
| Label flipping | OrganSMNIST | 42–51 | +3.88 pp |
| Overlay | OrganAMNIST | 42–46 | +0.73 pp |

For label flipping, the paired effect measures the difference between the attack-induced increase in targeted error under FedAvg and median aggregation.

For overlay poisoning, the paired effect measures the difference in accuracy changes between the two aggregation methods.

Positive values indicate that median aggregation performed better relative to its matched clean condition.

All paired effects are calculated before rounding. The abbreviation `pp` represents percentage points.

The results suggest that coordinate-wise median aggregation reduces the impact of targeted label flipping under the evaluated conditions. However, the improvement observed for overlay poisoning was smaller and varied across seeds.

Additional results are available in:

- [Final Test Results](quickstart-pytorch/defense_results.md#frozen-final-test-evaluation)
- [Per-Seed Test Summary](quickstart-pytorch/evaluation/final-test/summary.md)

## Reproducing the Results

The reproduction guide provides instructions for regenerating the reported test results from the 140 saved evaluation records.

It also includes instructions for independently evaluating the saved models on the validation and test datasets.

See [REPRODUCING.md](REPRODUCING.md) for the complete walkthrough and expected outputs.

## Limitations

Although the experimental results demonstrate improvements under certain poisoning conditions, several limitations remain:

- Three OrganAMNIST label-flipping conditions experienced numerical instability.
- Defense effectiveness varied across datasets and random seeds.
- Some classes exhibited low recall even under clean training conditions.
- The overlay comparison was limited to one dataset, one attacker fraction, and one patch configuration.
- Earlier experimental code repeatedly evaluated the official test split, creating a potential test-set leakage risk if those results influenced model selection.
- Some historical experiments lack complete source-code and environment records.

OrganSMNIST remains an exploratory comparison due to weak recall for certain classes. In particular, clean femur-right recall was zero for both aggregation methods on five seeds.

The results are specific to the evaluated datasets, training configurations, and attack conditions. They do not establish general robustness or clinical performance.

## Future Work

Future experiments will focus on expanding the defense evaluation across different poisoning configurations.

The planned work includes:

- Evaluating additional combinations of poisoned clients and label-flip rates.
- Completing the expanded defense matrices across all three Organ datasets.
- Investigating non-uniform client data distributions.
- Evaluating additional robust aggregation methods, such as trimmed mean.
- Exploring additional poisoning methods and backdoor attack configurations.
- Improving class-level performance and investigating numerical instability.
- Evaluating scalability using additional MedMNIST datasets.

The expanded defense matrices and experiment launcher have been prepared but have not yet been executed. Each dataset requires 300 additional attack conditions.

## Conclusion

This project evaluates the impact of data poisoning on federated learning for medical image classification and investigates coordinate-wise median aggregation as a potential defense.

The experimental results show that targeted label flipping can significantly affect class-level performance. Coordinate-wise median aggregation reduced the mean attack-induced targeted error across the three evaluated Organ datasets.

The overlay experiments also showed a smaller average improvement under median aggregation, although the results were less consistent across seeds.

Overall, the findings demonstrate the importance of evaluating both global accuracy and class-level metrics when studying federated learning security. Additional experiments are necessary to determine how well these defenses generalize to other attack configurations and client distributions.

## Project Documentation

| Documentation | Description |
|---|---|
| [Reproduction Guide](REPRODUCING.md) | Instructions for reproducing the final evaluation |
| [Experiment Setup](quickstart-pytorch/README.md) | Installation and experiment execution instructions |
| [Baseline Results](quickstart-pytorch/baseline_results.md) | Clean federated and centralized baseline experiments |
| [Poisoning Results](quickstart-pytorch/poisoning_results.md) | Attack configurations, protocols, and results |
| [Defense Results](quickstart-pytorch/defense_results.md) | Robust aggregation experiments and comparisons |
| [Evaluation](quickstart-pytorch/evaluation/) | Final evaluation protocols and saved results |
| [Results Directory](quickstart-pytorch/results/) | Experimental records and directory organization |

## References

1. Yang, J., et al. (2023). MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data*, 10, 41.

2. Flower: A Friendly Federated Learning Framework.  
   https://flower.ai/

3. Tolpegin, V., et al. Data Poisoning Attacks Against Federated Learning Systems.  
   https://arxiv.org/pdf/2007.08432

4. Rodríguez-Barroso, N., et al. Federated Learning Under Attack: Exposing Vulnerabilities through Data Poisoning Attacks in Computer Networks.  
   https://arxiv.org/pdf/2403.02983
