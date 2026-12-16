# rrm-pilot
# RRM-Pilot: Runtime Reliability Monitors under Image Corruptions

A reproducible pilot benchmark comparing three families of runtime reliability
monitors (predictive entropy, energy score, multi-scale Mahalanobis) on
ResNet-50 under five CIFAR-10-C corruptions, with 5 independent runs,
95% bootstrap confidence intervals and Wilcoxon tests.

**Status**: pilot study. This is the first step of a larger benchmark
(RRM-Vision), not a claim of state-of-the-art.

## Key result (to be filled after Day 3)

- On <corruption X>, <monitor A> outperforms <monitor B> in AUROC
  (Δ = <…>, 95% CI [<…>, <…>], Wilcoxon p = <…>).
- No single monitor dominates across all corruptions: reliability monitoring
  is not a one-size-fits-all problem.
- Latency overhead: <…> ms per batch on <hardware>.

## Setup

- Dataset: CIFAR-10-C (5 corruptions × 5 severities)
- Model: ResNet-50 (CIFAR-10 pretrained)
- Monitors: entropy, energy, multi-scale Mahalanobis
- Runs: 5 independent seeds
- Metrics: AUROC, FPR@95TPR, ECE, monitor latency
- Statistics: bootstrap 95% CI (10k resamples), Wilcoxon signed-rank

## Reproduce

```bash
git clone https://github.com/<you>/rrm-pilot.git
cd rrm-pilot
pip install -r requirements.txt
python experiments/run_pilot.py --config experiments/configs/pilot.yaml
