# RRM-Pilot: Runtime Reliability Monitors under Image Corruptions

A reproducible pilot benchmark comparing three families of runtime reliability
monitors — **predictive entropy**, **energy score**, and **diagonal Mahalanobis** —
on a CIFAR-10 CNN under three injected corruptions (Gaussian noise, Gaussian blur,
contrast/fog) across severities 1, 3 and 5.

**Status**: pilot study. This is the first step of a larger benchmark
(RRM-Vision), not a claim of state-of-the-art.

---

## Key results (severity 5, 5 independent runs)

![AUROC vs severity](results/figures/fig1_auroc_vs_severity.png)

| Corruption | Monitor | AUROC (mean ± std) | FPR@95 | ECE | Latency (ms/sample) |
|---|---|---|---|---|---|
| contrast_fog | energy | 0.676 ± 0.040 | 0.866 | 0.235 | 0.00095 |
| contrast_fog | entropy | 0.678 ± 0.043 | 0.820 | 0.235 | 0.00066 |
| contrast_fog | mahalanobis | 0.409 ± 0.023 | 0.978 | 0.235 | 0.02047 |
| gaussian_blur | energy | 0.619 ± 0.026 | 0.928 | 0.279 | 0.00095 |
| gaussian_blur | entropy | 0.603 ± 0.031 | 0.935 | 0.279 | 0.00065 |
| gaussian_blur | mahalanobis | 0.413 ± 0.035 | 0.963 | 0.279 | 0.02037 |
| gaussian_noise | energy | 0.718 ± 0.045 | 0.647 | 0.607 | 0.00091 |
| gaussian_noise | entropy | 0.688 ± 0.049 | 0.706 | 0.607 | 0.00068 |
| gaussian_noise | mahalanobis | 0.328 ± 0.024 | 0.977 | 0.607 | 0.01958 |

### Statistical tests (Wilcoxon signed-rank, severity 5, 15 paired conditions)

- **Energy vs Entropy**: W = 18.0, **p = 0.015** (Energy significantly better at severity 5)
- **Energy vs Mahalanobis**: W = 0.0, **p = 6.1e-05**
- **Entropy vs Mahalanobis**: W = 0.0, **p = 6.1e-05**

### Reliability vs cost trade-off

![Latency vs AUROC](results/figures/fig2_auroc_vs_latency.png)

### Main takeaways

1. **The ranking between entropy and energy flips with severity.** On clean data and
   severity 1, predictive entropy is stronger (e.g. clean AUROC 0.848 vs 0.792). At
   severity 5, energy overtakes entropy overall (Wilcoxon p = 0.015), mainly on
   Gaussian noise (0.718 vs 0.688) and Gaussian blur (0.619 vs 0.603).
2. **Diagonal Mahalanobis fails at within-corrupted-batch error detection**
   (AUROC 0.328–0.413 at severity 5), while costing ~20–30× more latency than
   entropy/energy (~0.020 ms vs ~0.0007 ms per sample).
3. **Calibration collapses under severe noise**: ECE rises from 0.044 (clean) to
   0.607 (Gaussian noise, severity 5).
4. **No single monitor wins everywhere**: reliability monitoring is a trade-off between
   AUROC, false-alarm rate (FPR@95), calibration and runtime cost.

---

## Setup

- Dataset: CIFAR-10 (500 test images sampled per run)
- Model: 4-epoch `SmallCNN` trained on CIFAR-10 (PyTorch, GPU T4)
- Corruptions: Gaussian noise, Gaussian blur, contrast/fog (severities 1, 3, 5)
- Monitors: predictive entropy, energy score, diagonal Mahalanobis on pooled features
- Runs: 5 independent seeds
- Metrics: AUROC, FPR@95TPR, ECE, monitor latency (ms/sample), accuracy
- Statistics: Wilcoxon signed-rank tests on severity-5 paired conditions

## Reproduce

```bash
git clone https://github.com/idi235/rrm-pilot.git
cd rrm-pilot
pip install -r requirements.txt
python run_pilot.py
