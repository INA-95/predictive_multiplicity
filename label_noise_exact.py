"""
Label noise and predictive multiplicity, with exact pattern enumeration.

Companion to "Model Class and Feature Availability in Predictive Multiplicity":
same evaluation (distinct prediction patterns, lexicographically first optimal
reference, eps in percentage points, record-weighted ambiguity and discrepancy,
depth-<=2 trees on binary features), now varying LABEL NOISE.

Parts
  check      Reproduce the paper's Sections 3.1, 3.2 and Table 1 (sanity check).
  synthetic  The paper's two synthetic setups with label noise added:
               XOR (y = x1 xor x2), linear vs. depth-2 trees
               five feature triples (y = x3), x3 included vs. withheld
             Each input combination is repeated so every setting has 2,000 records,
             then 0%, 10%, 20% of labels are flipped (nested), over 5 seeds.
  compas     Test 2 on the real COMPAS records (both feature conditions of the paper):
             replace each group's labels by its majority label ("clean"), flip 0-45%
             of labels again (nested, 5 seeds), and find the injected noise level
             that reproduces the ambiguity of the real labels.

Usage
  python label_noise_exact.py                  # everything
  python label_noise_exact.py --part compas    # one part

Data: data/compas_arrest_processed.csv (6,172 records; override with --compas).

Outputs go to results/ (CSV files and two figures). Requires numpy, pandas,
matplotlib.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from exact_multiplicity import evaluate, group_table

EPS = [0, 0.5, 1, 2]                 # percentage points, as in the paper's Table 1
NOISE = [0.0, 0.10, 0.20]
NOISE_GRID = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
N_SYNTHETIC = 2000
EPS_COLORS = {0: "#a0aec0", 0.5: "#2b6cb0", 1: "#c05621", 2: "#2f855a"}


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def nested_flips(y, rho, order):
    """Flip the first round(rho * n) labels of a fixed random order (nested noise)."""
    y = np.array(y).copy()
    k = int(round(rho * len(y)))
    y[order[:k]] = 1 - y[order[:k]]
    return y


def ci95(x):
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def load_compas(path):
    """The paper's 6,172 COMPAS records and its three binary features.

    Reads compas_arrest_processed.csv (label column "arrest", coded -1/+1, and
    binary feature columns). Features, in the paper's order:
      age_leq_25                 age below 25 (despite its name, this column is 1
                                 exactly when age < 25 in the ProPublica data)
      n_juvenile_felonies_geq_1  at least one juvenile felony
      n_priors_geq_1             at least one prior offense
    Also accepts ProPublica's raw compas-scores-two-years.csv, which gives the
    same records and labels after ProPublica's standard filters.
    """
    df = pd.read_csv(path)
    if "arrest" in df.columns:
        X = df[["age_leq_25", "n_juvenile_felonies_geq_1", "n_priors_geq_1"]].to_numpy(np.int8)
        y = (df["arrest"] == 1).astype(int).to_numpy()
        return X, y
    df = df[(df.days_b_screening_arrest.between(-30, 30)) & (df.is_recid != -1)
            & (df.c_charge_degree != "O") & (df.score_text != "N/A")]
    X = np.c_[df.age < 25, df.juv_fel_count >= 1, df.priors_count >= 1].astype(np.int8)
    return X, df.two_year_recid.to_numpy()


CONDITIONS = {"withheld": [0, 1], "included": [0, 1, 2]}   # prior-offense indicator


def summarize(df, keys):
    g = df.groupby(keys)
    out = g[["ambiguity", "discrepancy", "best_accuracy", "n_patterns"]].mean()
    out["ambiguity_ci95"] = g.ambiguity.apply(ci95)
    out["discrepancy_ci95"] = g.discrepancy.apply(ci95)
    return out.reset_index()


# ---------------------------------------------------------------------------
# check: reproduce the paper
# ---------------------------------------------------------------------------
PAPER_TABLE1 = {  # (condition, eps): (patterns, ambiguity %, discrepancy %)
    ("withheld", 0): (1, 0.00, 0.00), ("withheld", 0.5): (2, 1.04, 1.04),
    ("withheld", 1): (3, 3.37, 2.33), ("withheld", 2): (4, 3.37, 3.37),
    ("included", 0): (1, 0.00, 0.00), ("included", 0.5): (3, 53.09, 52.06),
    ("included", 1): (4, 55.43, 52.06), ("included", 2): (9, 65.42, 62.05),
}


def part_check(compas_path):
    print("=== Check: reproduce the paper ===")
    ok = True
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]); y = X[:, 0] ^ X[:, 1]
    lin, tree = evaluate("linear", X, y, [0])[0], evaluate("tree", X, y, [0])[0]
    ok &= (lin["n_patterns"], lin["ambiguity"], lin["discrepancy"]) == (4, 1.0, 0.5)
    ok &= (tree["n_patterns"], tree["ambiguity"]) == (1, 0.0)
    T = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 1, 0]]); y = T[:, 2]
    w, i = evaluate("tree", T[:, :2], y, [0])[0], evaluate("tree", T, y, [0])[0]
    ok &= (w["n_patterns"], round(w["ambiguity"], 2), round(w["discrepancy"], 2)) == (2, 0.4, 0.4)
    ok &= (i["n_patterns"], i["ambiguity"]) == (1, 0.0)
    print(f"  Sections 3.1 and 3.2: {'match' if ok else 'MISMATCH'}")
    X, y = load_compas(compas_path)
    t_ok = True
    for cond, cols in CONDITIONS.items():
        for r in evaluate("tree", X[:, cols], y, EPS):
            p = PAPER_TABLE1[(cond, r["eps_pp"])]
            got = (r["n_patterns"], round(100 * r["ambiguity"], 2), round(100 * r["discrepancy"], 2))
            t_ok &= got == p
    print(f"  Table 1 (COMPAS, n = {len(y)}): {'match' if t_ok else 'MISMATCH'}")
    return ok and t_ok


# ---------------------------------------------------------------------------
# synthetic: the paper's setups with label noise
# ---------------------------------------------------------------------------
def synthetic_settings():
    xor_inputs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    triples = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 1, 0]])
    return [
        # name, inputs, labels, model class, feature columns used
        ("XOR, linear", xor_inputs, xor_inputs[:, 0] ^ xor_inputs[:, 1], "linear", [0, 1]),
        ("XOR, depth-2 trees", xor_inputs, xor_inputs[:, 0] ^ xor_inputs[:, 1], "tree", [0, 1]),
        ("y = x3, x3 included", triples, triples[:, 2], "tree", [0, 1, 2]),
        ("y = x3, x3 withheld", triples, triples[:, 2], "tree", [0, 1]),
    ]


def part_synthetic(seeds, out):
    print("\n=== Synthetic setups from the paper, with label noise ===")
    rows = []
    for name, inputs, labels, model_class, cols in synthetic_settings():
        copies = N_SYNTHETIC // len(inputs)
        X = np.repeat(inputs, copies, axis=0)[:, cols]
        y_clean = np.repeat(labels, copies)
        for seed in seeds:
            order = np.random.default_rng(seed).permutation(len(y_clean))
            for rho in NOISE:
                y = nested_flips(y_clean, rho, order)
                for r in evaluate(model_class, X, y, EPS):
                    rows.append({"setting": name, "model_class": model_class,
                                 "copies_per_input": copies, "noise_rate": rho, "seed": seed, **r})
    df = pd.DataFrame(rows)
    df.to_csv(out / "synthetic_noise.csv", index=False)
    s = summarize(df, ["setting", "noise_rate", "eps_pp"])
    s["single_flip_prediction"] = df.groupby(["setting", "noise_rate", "eps_pp"]) \
        .single_flip_prediction.mean().values
    tab = s.pivot_table(index=["setting", "noise_rate"], columns="eps_pp", values="ambiguity")
    tab.columns = [f"amb @ {c} pp" for c in tab.columns]
    acc = s[s.eps_pp == 0].set_index(["setting", "noise_rate"]).best_accuracy
    tab["best accuracy"] = acc
    print("Ambiguity (%), mean over seeds; noise = share of labels flipped")
    print((100 * tab).round(1).to_string())
    return df, s


# ---------------------------------------------------------------------------
# compas: test 2 (clean, then re-inject noise)
# ---------------------------------------------------------------------------
def majority_labels(X, y):
    """Each record gets its group's majority label (ties go to 1)."""
    _, inv = np.unique(X, axis=0, return_inverse=True)
    inv = inv.ravel()
    rate = np.bincount(inv, weights=y) / np.bincount(inv)
    return (rate[inv] >= 0.5).astype(int), int(np.sum(np.isclose(rate, 0.5)))


def part_compas(compas_path, seeds, out):
    print("\n=== Test 2: COMPAS, clean labels then re-injected noise ===")
    X_all, y_real = load_compas(compas_path)
    rows, groups = [], []
    for cond, cols in CONDITIONS.items():
        X = X_all[:, cols]
        for r in evaluate("tree", X, y_real, EPS):
            rows.append({"condition": cond, "labels": "real", "noise_rate": np.nan,
                         "seed": -1, **r})
        for g in group_table(X, y_real):
            groups.append({"condition": cond, **g})
        y_clean, ties = majority_labels(X, y_real)
        if ties:
            print(f"  note: {ties} tied group(s) in condition {cond}; assigned label 1")
        for seed in seeds:
            order = np.random.default_rng(seed).permutation(len(y_clean))
            for rho in NOISE_GRID:
                y = nested_flips(y_clean, rho, order)
                for r in evaluate("tree", X, y, EPS):
                    rows.append({"condition": cond, "labels": "clean + injected noise",
                                 "noise_rate": rho, "seed": seed, **r})
    df = pd.DataFrame(rows)
    df.to_csv(out / "compas_reinject.csv", index=False)
    gt = pd.DataFrame(groups)
    gt.to_csv(out / "compas_groups.csv", index=False)

    print("\nGroups of identical records (real labels); minority share = flip rate that would")
    print("explain the group's mixed labels if its majority label were the true one:")
    show = gt.copy()
    show["minority_share"] = (100 * show.minority_share).round(1).astype(str) + "%"
    show["flip_cost_pp"] = show.flip_cost_pp.round(2)
    print(show.to_string(index=False))

    real = df[df.labels == "real"].set_index(["condition", "eps_pp"])
    inj = summarize(df[df.labels != "real"], ["condition", "noise_rate", "eps_pp"])
    print("\nAmbiguity (%) with clean labels plus injected noise (mean over seeds), vs. real labels:")
    tab = inj.pivot_table(index=["condition", "noise_rate"], columns="eps_pp", values="ambiguity")
    print((100 * tab).round(1).to_string())
    for cond in CONDITIONS:
        print(f"  real labels, {cond}: " + ", ".join(
            f"{e} pp -> {100 * real.loc[(cond, e), 'ambiguity']:.1f}%" for e in EPS))

    print("\nEffective noise level: injected flip rate at which mean ambiguity first reaches")
    print("the real labels' ambiguity (linear interpolation on the grid):")
    eff_rows = []
    for cond in CONDITIONS:
        for e in EPS[1:]:
            curve = inj[(inj.condition == cond) & (inj.eps_pp == e)].sort_values("noise_rate")
            target = real.loc[(cond, e), "ambiguity"]
            x, yv = curve.noise_rate.values, curve.ambiguity.values
            idx = np.flatnonzero(yv >= target - 1e-12)
            if len(idx) == 0:
                eff = np.nan
            elif idx[0] == 0:
                eff = 0.0
            else:
                j = idx[0]
                eff = x[j - 1] + (target - yv[j - 1]) * (x[j] - x[j - 1]) / (yv[j] - yv[j - 1])
            eff_rows.append({"condition": cond, "eps_pp": e, "real_ambiguity": target,
                             "effective_noise_rate": eff})
            txt = "not reached by 45%" if np.isnan(eff) else f"{100 * eff:.0f}%"
            print(f"  {cond:9s} eps = {e} pp: real ambiguity {100 * target:5.1f}% -> {txt}")
    pd.DataFrame(eff_rows).to_csv(out / "compas_effective_noise.csv", index=False)
    return df, inj, real


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_synthetic(s, out):
    import matplotlib.pyplot as plt
    settings = [x[0] for x in synthetic_settings()]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), sharey=True)
    for ax, name in zip(axes, settings):
        sub = s[s.setting == name]
        for e in EPS:
            d = sub[sub.eps_pp == e]
            lo = np.minimum(d.ambiguity_ci95, d.ambiguity)            # keep bars within 0-100%
            hi = np.minimum(d.ambiguity_ci95, 1 - d.ambiguity)
            ax.errorbar(100 * d.noise_rate, 100 * d.ambiguity, yerr=[100 * lo, 100 * hi],
                        marker="o", capsize=3, lw=2, color=EPS_COLORS[e], label=f"eps = {e} pp")
        ax.set_title(name)
        ax.set_xticks([100 * r for r in NOISE])
        ax.set_xlabel("labels flipped (%)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("ambiguity (% of records)")
    axes[0].legend(fontsize=8)
    fig.suptitle("The paper's synthetic setups with label noise (2,000 records, mean ± 95% interval over seeds)")
    fig.tight_layout()
    fig.savefig(out / "fig_synthetic_noise.png", dpi=160)
    plt.close(fig)


def fig_compas(inj, real, out):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, cond in zip(axes, CONDITIONS):
        for e in [0.5, 1, 2]:
            d = inj[(inj.condition == cond) & (inj.eps_pp == e)]
            ax.errorbar(100 * d.noise_rate, 100 * d.ambiguity, yerr=100 * d.ambiguity_ci95,
                        marker="o", capsize=3, lw=2, color=EPS_COLORS[e],
                        label=f"clean + noise, eps = {e} pp")
            ax.axhline(100 * real.loc[(cond, e), "ambiguity"], color=EPS_COLORS[e], ls="--", lw=1.2,
                       label=f"real labels, eps = {e} pp")
        ax.set_title(f"COMPAS, prior-offense feature {cond}")
        ax.set_xlabel("labels flipped after cleaning (%)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("ambiguity (% of records)")
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Test 2: group-majority labels with re-injected noise vs. the real labels")
    fig.tight_layout()
    fig.savefig(out / "fig_compas_reinject.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Label noise and multiplicity, exact enumeration")
    ap.add_argument("--part", default="all", choices=["all", "check", "synthetic", "compas"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--compas", default="data/compas_arrest_processed.csv")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.seeds))
    pd.set_option("display.width", 160)

    if args.part in ("all", "check"):
        part_check(args.compas)
    if args.part in ("all", "synthetic"):
        _, s = part_synthetic(seeds, out)
        fig_synthetic(s, out)
    if args.part in ("all", "compas"):
        _, inj, real = part_compas(args.compas, seeds, out)
        fig_compas(inj, real, out)
    print(f"\nResults and figures saved in {out}/")


if __name__ == "__main__":
    main()
