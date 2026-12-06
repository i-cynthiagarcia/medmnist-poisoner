# medmnist-poisoner

Evaluating the effects of data poisoning on a federated learning (FL) model for medical image classification, and testing robust aggregation defenses against it. (CSCI6330)

**Team:** Gabby Gutierrez, Norma Escalante, Cynthia Garcia, Stephanie Garcia

## Reproduce the final results

[Walkthrough](REPRODUCING.md): regenerate the reported test tables from the 140 saved result files, or independently score the frozen models on validation and test. Each procedure includes its expected output.

## Project Overview

Federated learning lets multiple clients (ex., hospitals) train a shared global model without pooling their raw data. That same decentralization makes FL vulnerbale to data poisoning: a malcious client can submit corrupted local updates to degrade or backdoor the global model.

We are simulating this setup using the [MedMNIST](https://medmnist.com) dataset and the [Flower](https://flower.ai/) FL framework. MedMNIST and Flower are used to train a clean federated baseline across multiple simulated clients, introduce one or more malicious/poisoned clients, measure damage to the model, then evaluate aggregation methods (for example, coordinate-wise median or trimmed mean, as a defense).

## Research Questions

Our revised focus now centers on measuring how poisoning affects the model rather than just if it does.
Research Questions:
1.) **How much** does a poisoned client degrade global model accuracy, and how does that scale with the degree/type of of poisoning. For example, like fraction of poisoned clients, or label-flip rate?
2.) Does introducing a **backdoor client** vs. just label-flipping or noise poisoning, produce a quality different failure mode?
3.) Can **robust aggregation** method reduce the measured degradation from (1) and (2)?

## Dataset

[MedMNIST v2](https://medmnist.com) — lightweight 2D biomedical image classification benchmarks. Candidate subsets under consideration:

- **OrganAMNIST / OrganCMNIST / OrganSMNIST** — abdominal CT, 11-class, used for the initial clean federated baseline
- **BreastMNIST** — breast ultrasound, binary-class, small (780 samples), for scaling experiments
- **TissueMNIST** — kidney cortex microscopy, 8-class, large (236k samples), for scaling experiments

## Approach

1. **Centralized baseline** — training a lightweight CNN on MedMNIST centrally as a reference point.
2. **Clean federated baseline** — partition the data across simulated clients (currently 20, uniform split) and train with Flower using FedAvg.
3. **Poisoned baseline** — introduce poisoned clients, like label-flipping, overlay/noise, or backdoor attacks, under both uniform and realistic client distributions. Also measure accuracy/degradation as a function of poisoning degree.
4. **Defense evaluation** — applying a robust aggregation, like coordinate-wise median or trimmed mean, and then compare recovered performance against the clean and poisoned baselines.

**Tools:** PyTorch, MedMNIST, Flower, NumPy, SciPy

## Status

**Frozen final test evaluation:** Completed for 140 saved round-five models on
the original, correctly labeled test splits. No label flips or overlays were
applied at test time. Within each seed, the analysis compares clean and
attacked FedAvg with clean and attacked coordinate-wise median:

| Comparison | Seeds | Mean paired effect favoring median |
|---|---|---:|
| Label flipping · OrganAMNIST | 42–51 | +13.24 pp |
| Label flipping · OrganCMNIST | 42–51 | +6.13 pp |
| Label flipping · OrganSMNIST | 42–51 | +3.88 pp |
| Overlay · OrganAMNIST | 42–46 | +0.73 pp |

For label flipping, the effect is FedAvg's attack-induced increase in
kidney-left → kidney-right error minus median's increase. For overlay, it is
median's attacked-minus-clean accuracy change minus FedAvg's. Values are
paired by seed and calculated before rounding; positive favors median. Results
are specific to these settings, and the five-seed overlay effects include
seeds favoring FedAvg. Earlier code repeatedly evaluated the test split;
selection based on those earlier metrics would pose a leakage risk, as noted
in the [baseline history](quickstart-pytorch/baseline_results.md#why-earlier-results-are-not-comparable).
See the [final test results](quickstart-pytorch/defense_results.md#frozen-final-test-evaluation)
and [per-seed summary](quickstart-pytorch/evaluation/final-test/summary.md).

**Completed Baselines:**
- ✅ **Clean federated baseline** (generation-v3, protocol-v1) — 105 runs across OrganAMNIST, OrganCMNIST, and OrganSMNIST with 5 seeds each; best configurations identified per dataset with seed extensions (42–51)
- ✅ **Label-flipping experiment executions** (generation-v3, protocols v1–v5) — 659 run records and 660 partition manifests across the three datasets:
  - Protocol-v1: Single-client 100%-flip trials (3 datasets × 5 seeds)
  - Protocol-v2: Dose-response sweep, 1 attacker (OrganAMNIST, 10 seeds)
  - Protocol-v3: Factorial matrix 1,2,4,8 attackers × 4 flip fractions (OrganAMNIST, 10 seeds; 3 known numerical instabilities at 4-attacker level)
  - Protocol-v4: Stability pilot (OrganCMNIST/OrganSMNIST, confirming same training settings handle the extreme attack conditions)
  - Protocol-v5: Full factorial matrices (OrganCMNIST 223 run records including partial attempts, OrganSMNIST 170 run records; 10 seeds each in the complete matrices)
- ✅ **Overlay feature-poisoning attack** (generation-v3, protocol-v1) — a 20%-client 6x6 bright-patch attack evaluated across five seeds (42–46) on OrganAMNIST; mean final-round validation accuracy change -3.52 pp under FedAvg

**Current milestone:**
- Label-flipping runs are preserved for defense evaluation; OrganAMNIST protocol-v3 analysis remains subject to three invalid cells
- 507 valid unique condition-seed cells across three datasets (OrganAMNIST: 167 from protocol-v3, OrganCMNIST: 170 from protocol-v5, OrganSMNIST: 170 from protocol-v5)
- Poisoning results and models are separated into `flipping` and `overlay` directories.
- The [median-vs-overlay defense comparison](quickstart-pytorch/defense_results.md#median-defense-vs-overlay-attack-organamnist) (generation-v2, protocol-v1) completed all 20 conditions for the same five seeds; on validation, median preserved 2.19 pp more mean accuracy relative to FedAvg, concentrated on the single worst-case seed (+11.08 pp), with one seed favoring FedAvg instead.
- Exploratory validation-only defense comparison completed for the four-client, 100%-flip OrganAMNIST attack. All ten median attack runs are valid, but only nine have completed median-clean controls; the comparison also reuses historical FedAvg records without source/environment manifests.
- The frozen 40-run OrganAMNIST comparison at learning rate 0.01 completed with no failed conditions. On validation, both aggregations passed the 75% mean clean-accuracy floor; median had a 17.82 pp smaller mean attack-induced targeted-error increase.
- The planned [OrganAMNIST defense matrix](quickstart-pytorch/defense_results.md#planned-organamnist-attack-matrix) varies poisoned clients and flip rates using the matched 0.01 controls. It retains the documented weak clean recall for some classes and seeds; passing the accuracy floor does not resolve that limitation.
- OrganCMNIST and OrganSMNIST each completed the [frozen 40-condition comparisons](quickstart-pytorch/defense_results.md#organcmnist-and-organsmnist-matched-40-run-comparisons) with both aggregations passing both mean clean floors on validation. Median reduced the validation mean attack-induced targeted-error increase by 9.92 pp and 7.93 pp, respectively, versus FedAvg; OrganSMNIST seed 44 favored FedAvg. Attacked kidney-left recall remained low. OrganSMNIST is exploratory: clean femur-right recall averaged 25.05% / 28.00% (FedAvg / median) but was zero for both on five seeds. Femur-right is a quality check, not the kidney-label-flipping target.
- The [OrganC/S defense matrices](quickstart-pytorch/defense_results.md#planned-organcmnist-and-organsmnist-attack-matrices) and an [all-dataset sweep launcher](quickstart-pytorch/README.md#all-three-expanded-defense-sweeps) are prepared, not yet run; each dataset requires 300 new attack conditions.

**Documentation:**
- Detailed baseline results in [quickstart-pytorch/baseline_results.md](quickstart-pytorch/baseline_results.md)
- Comprehensive poisoning results and protocol progression in [quickstart-pytorch/poisoning_results.md](quickstart-pytorch/poisoning_results.md)
- Defense pilots and per-seed validation comparisons in [quickstart-pytorch/defense_results.md](quickstart-pytorch/defense_results.md)
- Final test protocol, model manifest, and results in [quickstart-pytorch/evaluation/](quickstart-pytorch/evaluation/)
- Quickstart instructions and running experiments in [quickstart-pytorch/README.md](quickstart-pytorch/README.md)

## References

- J. Yang et al., "MedMNIST v2 - A large-scale lightweight benchmark for 2D and 3D biomedical image classification," *Scientific Data*, vol. 10, no. 1, p. 41, 2023.
- Flower: A Friendly Federated Learning Framework. https://flower.ai/
- Tolpegin et al., "Data Poisoning Attacks Against Federated Learning Systems." https://arxiv.org/pdf/2007.08432
- Rodríguez-Barroso et al., "Federated Learning Under Attack: Exposing Vulnerabilities through Data Poisoning Attacks in Computer Networks." https://arxiv.org/pdf/2403.02983





