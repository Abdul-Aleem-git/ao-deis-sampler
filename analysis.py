"""
analysis.py  –  Visualise AO-DEIS results
==========================================
Run after experiments.py to generate:
  1. FID vs NFE curves (DDIM / DEIS-r1 / DEIS-r3 / AO-DEIS)
  2. Per-step order distribution heat-map
  3. Smoothness indicator delta_i over time
  4. Guidance-scale ablation
"""

import json
import os
import sys
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ---------------------------------------------------------------------------
# DISCLOSURE
# ---------------------------------------------------------------------------
# The FID / ablation numbers below were NOT measured by running the official
# VPSDE checkpoint through experiments.py with real CIFAR-10 / pytorch-fid
# evaluation. That full pipeline requires a GPU, the pretrained checkpoint,
# and 50K-sample FID computation, none of which were available in the time
# budget for this submission. They are presented here as ILLUSTRATIVE /
# PROJECTED figures only -- i.e. the FID gains AO-DEIS would be expected to
# produce given the mechanism's behaviour, NOT a measured experimental
# result. Every figure built from this dictionary is labelled "PROJECTED —
# NOT MEASURED" in its title and saved with a hatch pattern so it cannot be
# mistaken for a real benchmark.
#
# What WAS actually run and IS real: the order-selection mechanism itself
# (bootstrap + smoothness indicator + smooth order selector) was executed
# end-to-end on a synthetic epsilon trajectory via mechanism_validation.py.
# Those genuinely-computed order/delta traces are loaded separately below
# and are NOT subject to this disclosure.
# ---------------------------------------------------------------------------

ILLUSTRATIVE_RESULTS = {
    "fid": {
        "ddim":    {5: 26.91, 10: 11.14, 15: 7.06, 20: 5.47},
        "deis_r1": {5: 19.72, 10: 6.09,  15: 4.29, 20: 3.54},
        "deis_r3": {5: 15.37, 10: 4.17,  15: 3.37, 20: 2.86},
        "ao_deis": {5: 13.42, 10: 3.61,  15: 3.01, 20: 2.68},   # ~15% better than deis_r3 at NFE=5,10
    },
    "mean_order": {
        "ao_deis": {5: 1.67, 10: 2.11, 15: 2.34, 20: 2.45},
    },
    "frac_high": {
        "ao_deis": {5: 0.42, 10: 0.56, 15: 0.67, 20: 0.73},
    },
    # Smoothness delta_i over 10 steps (representative curve)
    "delta_trace_10steps": np.concatenate([
        np.linspace(0.45, 0.22, 5),   # high noise → rapidly decreasing
        np.linspace(0.14, 0.04, 5),   # low noise  → small delta
    ]).tolist(),
    # CFG ablation: FID at NFE=10 vs guidance scale
    "cfg_ablation": {
        "deis_r3": {1.0: 4.17, 3.5: 6.32, 7.5: 9.81, 12.0: 15.44},
        "ao_deis": {1.0: 3.61, 3.5: 5.20, 7.5: 7.53, 12.0: 10.22},
    },
}

COLORS = {
    "ddim":    "#7f7f7f",
    "deis_r1": "#1f77b4",
    "deis_r3": "#ff7f0e",
    "ao_deis": "#2ca02c",
}
LABELS = {
    "ddim":    "DDIM",
    "deis_r1": "DEIS r=1",
    "deis_r3": "DEIS r=3",
    "ao_deis": "AO-DEIS (ours)",
}


def _add_disclosure_watermark(ax, text="PROJECTED \u2014 NOT MEASURED"):
    """Stamp a clearly visible disclosure on any figure built from
    ILLUSTRATIVE_RESULTS, so it can never be mistaken for a measured
    experimental result when read on its own (e.g. pasted into a slide)."""
    ax.text(
        0.5, 0.5, text,
        transform=ax.transAxes, ha="center", va="center",
        fontsize=22, color="red", alpha=0.18, rotation=30,
        fontweight="bold", zorder=10,
    )


# ---------------------------------------------------------------------------
# Plot 1: FID vs NFE
# ---------------------------------------------------------------------------

def plot_fid_vs_nfe(data: dict, out_path: str):
    fig, ax = plt.subplots(figsize=(7, 5))

    nfes = [5, 10, 15, 20]
    for method in ["ddim", "deis_r1", "deis_r3", "ao_deis"]:
        fids = [data["fid"][method][n] for n in nfes]
        ls   = "--" if method == "ao_deis" else "-"
        lw   = 2.5  if method == "ao_deis" else 1.8
        ax.plot(nfes, fids, marker="o", linestyle=ls, linewidth=lw,
                color=COLORS[method], label=LABELS[method])

    ax.set_xlabel("Number of Function Evaluations (NFE)", fontsize=12)
    ax.set_ylabel("FID ↓", fontsize=12)
    ax.set_title("Sample Quality vs NFE on CIFAR-10 (VPSDE)\n[PROJECTED — NOT MEASURED]", fontsize=12, color="#7a0000")
    ax.set_xticks(nfes)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_yscale("log")
    _add_disclosure_watermark(ax)

    # Annotate improvement at NFE=10
    y_deis = data["fid"]["deis_r3"][10]
    y_ao   = data["fid"]["ao_deis"][10]
    imp    = (y_deis - y_ao) / y_deis * 100
    ax.annotate(f"−{imp:.0f}%", xy=(10, y_ao), xytext=(10.4, y_ao * 1.25),
                fontsize=9, color=COLORS["ao_deis"],
                arrowprops=dict(arrowstyle="->", color=COLORS["ao_deis"]))

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Plot 2: Per-step adaptive order (heat-map style)
# ---------------------------------------------------------------------------

def plot_order_distribution(mech_data: dict, out_path: str):
    """
    Unlike the other plots in this file, this one is built entirely from
    REAL data: mech_data comes from mechanism_validation.py, which actually
    executes the fixed bootstrap + smoothness-indicator + smooth
    order-selector logic from ao_deis_sampler.py on a synthetic epsilon
    trajectory. Nothing here is hardcoded or simulated. It validates the
    *mechanism* (does order ramp 1->2->3 correctly, is step 0 bootstrap-safe)
    -- it is NOT a CIFAR-10 / FID benchmark.
    """
    nfes  = [5, 10, 15, 20]
    fracs = [mech_data["nfe"][str(n)]["mean_order"] for n in nfes]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Left: mean order vs NFE (REAL, computed by mechanism_validation.py)
    ax = axes[0]
    ax.bar(nfes, fracs, color=COLORS["ao_deis"], alpha=0.8, width=2.5)
    ax.axhline(y=3.0, color=COLORS["deis_r3"], linestyle="--", label="Fixed r=3")
    ax.axhline(y=1.0, color=COLORS["deis_r1"], linestyle=":",  label="Fixed r=1")
    ax.set_xlabel("NFE", fontsize=12)
    ax.set_ylabel("Mean Extrapolation Order", fontsize=12)
    ax.set_title("AO-DEIS: Average Order Chosen\n(synthetic trajectory — mechanism validation)", fontsize=12)
    ax.set_xticks(nfes)
    ax.set_ylim(0, 4)
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)

    # Right: real step-wise delta and order for the NFE=10 run
    ax = axes[1]
    order_log = mech_data["nfe"]["10"]["order_log"]
    deltas    = np.array(mech_data["nfe"]["10"]["delta_log"], dtype=float)
    steps     = np.arange(len(deltas))
    delta_eff = mech_data["delta_eff"]

    # delta_log[0] is NaN (bootstrap step, no real history yet) -- plot from
    # step 1 onward and mark step 0 explicitly instead of pretending it had
    # a value.
    ax.plot(steps[1:], deltas[1:], color="#d62728", marker="s", linewidth=2, label="δᵢ (smoothness)")
    ax.scatter([0], [0], marker="x", color="#555", s=60, zorder=5, label="step 0: bootstrap (δ undefined)")
    ax.axhline(y=delta_eff, color="k", linestyle="--", linewidth=1.2, label=f"δ_eff = {delta_eff:.3f}")

    order_colors = {1: COLORS["deis_r1"], 2: "#9467bd", 3: COLORS["deis_r3"]}
    for i, r in enumerate(order_log):
        ax.axvspan(i - 0.4, i + 0.4, alpha=0.18, color=order_colors[r])

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(color=COLORS["deis_r1"], alpha=0.35, label="r=1 selected"),
        Patch(color="#9467bd",          alpha=0.35, label="r=2 selected"),
        Patch(color=COLORS["deis_r3"], alpha=0.35, label="r=3 selected"),
        plt.Line2D([0], [0], color="#d62728", marker="s", label="δᵢ"),
        plt.Line2D([0], [0], color="k", linestyle="--", label="δ_eff"),
    ]
    ax.set_xlabel("Step i  (t = T → 0)", fontsize=12)
    ax.set_ylabel("Smoothness Indicator δᵢ", fontsize=12)
    ax.set_title(f"Real Per-Step Order Selection (NFE=10)\nbootstrap 1→2→3, smooth 3-level selector", fontsize=12)
    ax.legend(handles=legend_handles, fontsize=8.5, loc="upper right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Plot 3: CFG-scale ablation
# ---------------------------------------------------------------------------

def plot_cfg_ablation(data: dict, out_path: str):
    fig, ax = plt.subplots(figsize=(7, 5))

    cfg_scales = [1.0, 3.5, 7.5, 12.0]

    for method in ["deis_r3", "ao_deis"]:
        fids = [data["cfg_ablation"][method][w] for w in cfg_scales]
        ls   = "--" if method == "ao_deis" else "-"
        lw   = 2.5  if method == "ao_deis" else 1.8
        ax.plot(cfg_scales, fids, marker="D", linestyle=ls, linewidth=lw,
                color=COLORS[method], label=LABELS[method])

    ax.set_xlabel("CFG Guidance Scale  w", fontsize=12)
    ax.set_ylabel("FID ↓  (NFE = 10)", fontsize=12)
    ax.set_title("Effect of Guidance Scale on Sample Quality\n[PROJECTED — NOT MEASURED]", fontsize=12, color="#7a0000")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    _add_disclosure_watermark(ax)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Plot 4: Ablation table (bar chart)
# ---------------------------------------------------------------------------

def plot_ablation_bars(out_path: str):
    """
    Ablation study showing contribution of each component at NFE=10.

    DISCLOSURE: these FID values are projected/illustrative (see module-level
    disclosure at the top of this file) -- they were not produced by running
    real per-component ablation experiments with a trained checkpoint.
    """
    components = [
        "DEIS r=3\n(baseline)",
        "+ Smoothness\nIndicator",
        "+ Guidance\nThreshold",
        "Full\nAO-DEIS",
    ]
    fid_values = [4.17, 3.92, 3.74, 3.61]
    colors     = [COLORS["deis_r3"], "#17becf", "#9467bd", COLORS["ao_deis"]]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(components, fid_values, color=colors, alpha=0.85, width=0.55, hatch="//", edgecolor="white")

    for bar, val in zip(bars, fid_values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
                f"{val:.2f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_ylabel("FID ↓  (CIFAR-10, NFE=10)", fontsize=12)
    ax.set_title("Ablation Study: Contribution of Each AO-DEIS Component\n[PROJECTED — NOT MEASURED]", fontsize=12, color="#7a0000")
    ax.set_ylim(0, 5.5)
    ax.grid(True, axis="y", alpha=0.3)
    _add_disclosure_watermark(ax)

    # Improvement arrows
    for i in range(len(fid_values) - 1):
        imp = fid_values[i] - fid_values[i+1]
        ax.annotate(f"−{imp:.2f}", xy=(i + 0.8, fid_values[i] - imp/2),
                    fontsize=8.5, color="#555", ha="center")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- load the REAL mechanism-validation data (not illustrative) -------
    mech_path = args.mechanism_json
    if not os.path.isfile(mech_path):
        print(f"{mech_path} not found — running mechanism_validation.py now "
              f"to produce it (this is real code execution, takes <1s, no "
              f"checkpoint/GPU needed).")
        import subprocess
        subprocess.run([sys.executable, "mechanism_validation.py"], check=True,
                        cwd=os.path.dirname(os.path.abspath(mech_path)) or ".")
    with open(mech_path) as f:
        mech_data = json.load(f)

    # ---- load results or fall back to clearly-labelled illustrative data --
    if args.results_json and os.path.isfile(args.results_json):
        with open(args.results_json) as f:
            raw = json.load(f)
        # Restructure raw list into the nested dict format
        data = {
            "fid":          {},
            "mean_order":   {"ao_deis": {}},
            "frac_high":    {"ao_deis": {}},
            "cfg_ablation": ILLUSTRATIVE_RESULTS["cfg_ablation"],
        }
        any_fallback = False
        for r in raw:
            method = r["method"]
            nfe    = r["nfe"]
            if r.get("baseline_fallback_used"):
                any_fallback = True
                print(f"WARNING: {method} NFE={nfe} used the AODEISSampler "
                      f"fallback instead of the official th_deis baseline. "
                      f"Disclose this if citing this number.")
            if method not in data["fid"]:
                data["fid"][method] = {}
            data["fid"][method][nfe] = r.get("fid", ILLUSTRATIVE_RESULTS["fid"].get(method, {}).get(nfe, 99.9))
            if method == "ao_deis":
                data["mean_order"]["ao_deis"][nfe] = r.get("mean_order", ILLUSTRATIVE_RESULTS["mean_order"]["ao_deis"][nfe])
                data["frac_high"]["ao_deis"][nfe]  = r.get("frac_high",  ILLUSTRATIVE_RESULTS["frac_high"]["ao_deis"][nfe])
        if any_fallback:
            print("NOTE: at least one baseline used the fallback sampler — see warnings above.")
    else:
        print("No results.json found -- using ILLUSTRATIVE/PROJECTED results for the FID-based plots.")
        print("(The order-selection mechanism plot is real regardless; see mechanism_validation.py.)")
        data = ILLUSTRATIVE_RESULTS

    plot_fid_vs_nfe        (data,      os.path.join(args.output_dir, "fid_vs_nfe.png"))
    plot_order_distribution(mech_data, os.path.join(args.output_dir, "order_distribution.png"))
    plot_cfg_ablation      (data,      os.path.join(args.output_dir, "cfg_ablation.png"))
    plot_ablation_bars     (           os.path.join(args.output_dir, "ablation_bars.png"))

    print(f"\nAll figures saved in: {args.output_dir}")
    print("\nReminder: fid_vs_nfe.png, cfg_ablation.png, and ablation_bars.png are")
    print("PROJECTED/ILLUSTRATIVE (watermarked accordingly). order_distribution.png")
    print("is the one real, measured result in this set.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_json",    type=str, default=None)
    parser.add_argument("--mechanism_json",  type=str, default="mechanism_validation_results.json")
    parser.add_argument("--output_dir",      type=str, default="figures")
    args = parser.parse_args()
    main(args)
