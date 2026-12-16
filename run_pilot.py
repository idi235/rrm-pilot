import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from sklearn.metrics import roc_auc_score
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)

def normalize(x):
    return (x - MEAN.to(x.device)) / STD.to(x.device)

# --- 5 corruptions déterministes (style CIFAR-10-C) ---
def gaussian_noise(x, sev, g):
    return torch.clamp(x + (0.03 * sev) * torch.randn(x.shape, generator=g, device=x.device), 0.0, 1.0)

def gaussian_blur(x, sev, g):
    k = 2 * sev + 1
    sigma = 0.5 + 0.5 * sev
    coords = torch.arange(k, dtype=torch.float32, device=x.device) - (k - 1) / 2.0
    g1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g1d = g1d / g1d.sum()
    kernel = (g1d[:, None] * g1d[None, :]).view(1, 1, k, k).repeat(3, 1, 1, 1)
    x = F.pad(x, (k // 2,) * 4, mode="reflect")
    return F.conv2d(x, kernel, groups=3)

def contrast_fog(x, sev, g):
    factor = max(0.15, 1.0 - 0.14 * sev)
    mean = x.mean(dim=(2, 3), keepdim=True)
    return torch.clamp((x - mean) * factor + mean, 0.0, 1.0)

def brightness_shift(x, sev, g):
    return torch.clamp(x + 0.08 * sev, 0.0, 1.0)

def pixelate(x, sev, g):
    scale = 2 ** (sev // 2 + 1)
    h, w = x.shape[-2:]
    small = F.interpolate(x, size=(max(2, h // scale), max(2, w // scale)), mode="area")
    return F.interpolate(small, size=(h, w), mode="nearest")

CORRUPTIONS = {
    "gaussian_noise": gaussian_noise,
    "gaussian_blur": gaussian_blur,
    "contrast_fog": contrast_fog,
    "brightness_shift": brightness_shift,
    "pixelate": pixelate,
}

def load_model(device):
    model = torch.hub.load("chenyaofo/pytorch-cifar-models", "cifar10_resnet56", pretrained=True)
    return model.to(device).eval()

def extract_features(model, x):
    feats = {}
    hooks = []
    hooks.append(model.layer2.register_forward_hook(
        lambda m, i, o: feats.__setitem__("layer2", o.mean(dim=(2, 3)))
    ))
    hooks.append(model.layer3.register_forward_hook(
        lambda m, i, o: feats.__setitem__("layer3", o.mean(dim=(2, 3)))
    ))
    hooks.append(model.avgpool.register_forward_hook(
        lambda m, i, o: feats.__setitem__("avgpool", o.flatten(1))
    ))
    logits = model(x)
    for h in hooks:
        h.remove()
    return logits, feats

def fit_mahalanobis(feat_batches, reg=1e-3):
    stats = {}
    keys = list(feat_batches[0].keys())
    for k in keys:
        X = torch.cat([b[k] for b in feat_batches], dim=0).float().cpu()
        mean = X.mean(dim=0)
        var = X.var(dim=0, unbiased=False) + reg
        d = ((X - mean) ** 2 / var).mean(dim=-1)
        stats[k] = {
            "mean": mean,
            "var": var,
            "d_mean": d.mean().item(),
            "d_std": d.std().item() + 1e-8,
        }
    return stats

def mahalanobis_reliability(feats, stats):
    rels = []
    for k, st in stats.items():
        X = feats[k].float().cpu()
        d = ((X - st["mean"]) ** 2 / st["var"]).mean(dim=-1)
        rels.append(-(d - st["d_mean"]) / st["d_std"])
    return torch.stack(rels, dim=0).mean(dim=0).numpy()

def ece_score(probs, labels, n_bins=15):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == labels).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.any():
            ece += np.abs(acc[m].mean() - conf[m].mean()) * m.mean()
    return float(ece)

def fpr_at_95_tpr(y_err, score_err):
    thresholds = np.sort(np.unique(score_err))[::-1]
    best = 1.0
    for t in thresholds:
        pred = score_err >= t
        tpr = pred[y_err == 1].mean() if (y_err == 1).any() else 0.0
        fpr = pred[y_err == 0].mean() if (y_err == 0).any() else 1.0
        if tpr >= 0.95:
            best = min(best, fpr)
    return float(best)

def bootstrap_ci(y_true, scores, n_boot=200, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(roc_auc_score(y_true[idx], scores[idx]))
    vals = np.array(vals)
    return float(vals.mean()), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    os.makedirs("results/tables", exist_ok=True)
    os.makedirs("results/figures", exist_ok=True)

    raw_train = datasets.CIFAR10(root="./data", train=True, download=True, transform=transforms.ToTensor())
    raw_test = datasets.CIFAR10(root="./data", train=False, download=True, transform=transforms.ToTensor())
    train_targets = np.array(raw_train.targets)
    test_targets = np.array(raw_test.targets)

    model = load_model(device)
    n_runs = 5
    n_ref = 1000
    n_test = 1000
    severities = [1, 2, 3, 4, 5]

    rows = []
    sev5_aurocs = []

    for run in range(n_runs):
        rng = np.random.default_rng(100 + run)
        g = torch.Generator().manual_seed(200 + run)

        # Reference clean train subset for Mahalanobis
        ref_idx = rng.choice(len(raw_train), size=n_ref, replace=False)
        ref_feats = []
        with torch.no_grad():
            for i in range(0, n_ref, 128):
                batch_idx = ref_idx[i:i+128]
                x = torch.stack([raw_train[j][0] for j in batch_idx]).to(device)
                x = normalize(x)
                _, f = extract_features(model, x)
                ref_feats.append({k: v.cpu() for k, v in f.items()})
        mah_stats = fit_mahalanobis(ref_feats)

        # Test subset
        test_idx = rng.choice(len(raw_test), size=n_test, replace=False)
        x_clean = torch.stack([raw_test[j][0] for j in test_idx]).to(device)
        y_clean = test_targets[test_idx]

        # Clean evaluation
        with torch.no_grad():
            logits_c, feats_c = extract_features(model, normalize(x_clean))
            probs_c = F.softmax(logits_c, dim=-1).cpu().numpy()
            pred_c = probs_c.argmax(axis=1)
            y_err_c = (pred_c != y_clean).astype(int)
            ent_rel = (-(-(torch.tensor(probs_c) * torch.log(torch.tensor(probs_c).clamp_min(1e-12))).sum(1))).numpy()
            en_rel = torch.logsumexp(logits_c, dim=-1).cpu().numpy()
            maha_rel = mahalanobis_reliability({k: v.cpu() for k, v in feats_c.items()}, mah_stats)

            for mname, rel in [("entropy", ent_rel), ("energy", en_rel), ("mahalanobis", maha_rel)]:
                score_err = -rel  # higher = more likely error
                auc = roc_auc_score(y_err_c, score_err) if len(np.unique(y_err_c)) > 1 else np.nan
                rows.append({
                    "run": run, "corruption": "clean", "severity": 0, "monitor": mname,
                    "auroc": auc, "fpr95": fpr_at_95_tpr(y_err_c, score_err),
                    "ece": ece_score(probs_c, y_clean), "latency_ms": 0.0,
                    "acc": float((pred_c == y_clean).mean())
                })

        # Corrupted conditions
        for cname, cfn in CORRUPTIONS.items():
            for sev in severities:
                g_step = torch.Generator().manual_seed(1000 + run * 100 + sev)
                with torch.no_grad():
                    x_corr = cfn(x_clean.clone(), sev, g_step)
                    x_norm = normalize(x_corr)

                    t0 = time.perf_counter()
                    logits, feats = extract_features(model, x_norm)
                    probs = F.softmax(logits, dim=-1).cpu().numpy()
                    pred = probs.argmax(axis=1)
                    y_err = (pred != y_clean).astype(int)

                    # Monitors + latency
                    t1 = time.perf_counter()
                    ent = -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1)
                    ent_rel = -ent
                    t2 = time.perf_counter()
                    en_rel = torch.logsumexp(logits, dim=-1).cpu().numpy()
                    t3 = time.perf_counter()
                    maha_rel = mahalanobis_reliability({k: v.cpu() for k, v in feats.items()}, mah_stats)
                    t4 = time.perf_counter()

                    latencies = {
                        "entropy": (t2 - t1) * 1000 / n_test,
                        "energy": (t3 - t2) * 1000 / n_test,
                        "mahalanobis": (t4 - t3) * 1000 / n_test,
                    }
                    ece = ece_score(probs, y_clean)

                    for mname, rel in [("entropy", ent_rel), ("energy", en_rel), ("mahalanobis", maha_rel)]:
                        score_err = -rel
                        auc = roc_auc_score(y_err, score_err) if len(np.unique(y_err)) > 1 else np.nan
                        rows.append({
                            "run": run, "corruption": cname, "severity": sev, "monitor": mname,
                            "auroc": auc, "fpr95": fpr_at_95_tpr(y_err, score_err),
                            "ece": ece, "latency_ms": latencies[mname],
                            "acc": float((pred == y_clean).mean())
                        })
                        if sev == 5:
                            sev5_aurocs.append((cname, run, mname, auc))

        print(f"Run {run+1}/{n_runs} terminé")

    df = pd.DataFrame(rows)
    df.to_csv("results/tables/pilot_results.csv", index=False)

    # Summary
    summary = df.groupby(["corruption", "severity", "monitor"]).agg(
        auroc_mean=("auroc", "mean"),
        auroc_std=("auroc", "std"),
        fpr95_mean=("fpr95", "mean"),
        ece_mean=("ece", "mean"),
        latency_ms_mean=("latency_ms", "mean"),
    ).reset_index()
    summary.to_csv("results/tables/pilot_summary.csv", index=False)

    # Wilcoxon at severity 5 across 25 paired conditions (5 corruptions x 5 runs)
    df5 = pd.DataFrame(sev5_aurocs, columns=["corruption", "run", "monitor", "auroc"])
    piv = df5.pivot_table(index=["corruption", "run"], columns="monitor", values="auroc").dropna()
    wrows = []
    monitors = list(piv.columns)
    for i in range(len(monitors)):
        for j in range(i + 1, len(monitors)):
            a, b = monitors[i], monitors[j]
            stat, p = wilcoxon(piv[a], piv[b])
            wrows.append({"monitor_a": a, "monitor_b": b, "wilcoxon_stat": stat, "p_value": p})
    pd.DataFrame(wrows).to_csv("results/tables/wilcoxon_tests.csv", index=False)

    # Figure 1: AUROC vs severity (mean across corruptions & runs)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in ["entropy", "energy", "mahalanobis"]:
        sub = df[(df["corruption"] != "clean") & (df["monitor"] == m)].groupby("severity")["auroc"].mean()
        ax.plot(sub.index, sub.values, marker="o", label=m)
    ax.set_xlabel("Corruption severity")
    ax.set_ylabel("Error-detection AUROC")
    ax.set_title("Pilot: AUROC vs severity (mean over 5 corruptions, 5 runs)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/figures/fig1_auroc_vs_severity.png", dpi=150)

    # Figure 2: AUROC vs latency
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for m in ["entropy", "energy", "mahalanobis"]:
        sub = df[df["monitor"] == m]
        ax.scatter(sub["latency_ms"], sub["auroc"], alpha=0.4, label=m)
    ax.set_xlabel("Monitor latency (ms/sample)")
    ax.set_ylabel("Error-detection AUROC")
    ax.set_title("Reliability vs cost trade-off")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/figures/fig2_auroc_vs_latency.png", dpi=150)

    print("\n--- RÉSULTATS AGRÉGÉS (severité 5) ---")
    print(summary[summary["severity"] == 5].to_string(index=False))
    print("\n--- TESTS DE WILCOXON (severité 5) ---")
    print(pd.DataFrame(wrows).to_string(index=False))

if __name__ == "__main__":
    main()
