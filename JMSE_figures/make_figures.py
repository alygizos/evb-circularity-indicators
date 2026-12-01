"""
Regenerates the manuscript figures (Figs. 2-8) in one consistent style.

Run from anywhere:  python JMSE_figures/make_figures.py
Outputs (PNG + PDF, and the plotted values as CSV) are written to JMSE_figures/output/.

Data sources:
  Fig 2  framework diagram (drawn here)
  Fig 3  inputs/debug_combined_values_used.csv              (baseline values reported in the manuscript)
  Fig 4  PCI Monte Carlo from <chemistry>/Code/PCI/pci_indicator_v2.py, 1000 samples, +/-5 %
  Fig 5  CI Monte Carlo from inputs/CI_final.py              (seeds 42/43/44)
  Fig 6  CI one-at-a-time sensitivity from inputs/CI_final.py (+/-5 %)
  Fig 7  inputs/combined_sobol_NMC811_LFP_Lithium.csv
  Fig 8  sensitivity S1-S3 study files (NMC csv, LFP xlsx) via inputs/sensitivity_barplot_NMC_LFP.py

Material-level PCI values are bounded to [0, 1], as in pci_indicator_v2.py, so iron and
phosphorus (no recovery credit in the LFP baseline) contribute zero: LFP PCI = 0.311.
The helper scripts are imported read-only; their own hard-coded paths are not used.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# ------------------------------------------------------------------ paths
OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)
ROOT = Path(__file__).resolve().parents[1]           # repository root
PF = Path(__file__).resolve().parent / "inputs"
NMC_CODE = ROOT / "JMSE_NMC811_codes_box" / "Code"
LFP_CODE = ROOT / "JMSE_LFP_codes_box" / "Code"

# ------------------------------------------------------------------ style
CHEM = {  # one colour per chemistry, used in every figure
    "NMC 811":   {"color": "#0E6E6A", "hatch": ""},
    "LFP":       {"color": "#6FBFAE", "hatch": ""},
    "LFP solid": {"color": "#D6EFE8", "hatch": "///"},
}
TOTAL_COLOR = "#2F3E46"
WORST, BEST = "#D55E00", "#0072B2"          # Okabe-Ito vermillion / blue
EDGE = "#222222"
YLAB = "Indicator value\n(0–1, higher = more circular)"

STYLE = {
    "font.family": "Arial", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#E3E3E3", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "hatch.linewidth": 0.6, "hatch.color": "#5E8F86",
    "savefig.dpi": 600, "savefig.bbox": "tight", "pdf.fonttype": 42,
}
plt.rcParams.update(STYLE)
FULL, HALF = 7.0, 3.5     # inches: double- and single-column width


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print("saved", name)


def bar(ax, x, h, w, chem, err=None, label=None, **kw):
    s = CHEM[chem]
    return ax.bar(x, h, w, color=s["color"], hatch=s["hatch"], edgecolor=EDGE, linewidth=0.6,
                  yerr=err, capsize=2.2, error_kw={"elinewidth": 0.8, "capthick": 0.8, "ecolor": EDGE},
                  label=label, **kw)


def value_labels(ax, xs, tops, vals, size=7):
    for x, t, v in zip(xs, tops, vals):
        ax.text(x, t + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=size, rotation=90)


def load_module(name, path):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.path.pop(0)
    plt.rcParams.update(STYLE)   # imported scripts may change global style
    return mod


def chem_legend(ax, chems, **kw):
    h = [Patch(facecolor=CHEM[c]["color"], hatch=CHEM[c]["hatch"], edgecolor=EDGE, linewidth=0.6, label=c)
         for c in chems]
    return ax.legend(handles=h, frameon=False, **kw)



# ================================================================== LFP PCI (clipped, Dec 2026)
_LFP_PCI = None
def lfp_pci_clipped():
    """LFP / LFP-solid PCI with material-level PCI bounded to [0, 1] (as in pci_indicator_v2.py).
    Replaces the earlier unclipped value (0.240). Scenario transforms replicate
    sensitivity/lfp_sensitivity_lite.py: S2 scales F_r by the recovery multiplier, S3 sets C_r."""
    global _LFP_PCI
    if _LFP_PCI is not None:
        return _LFP_PCI
    import csv, io, tempfile
    lfp = load_module("pci_lfp_c", LFP_CODE / "PCI" / "pci_indicator_v2.py")
    def run(csv_path, recov=1.0, coll=None):
        rows = list(csv.reader(open(csv_path)))
        for r in rows[2:]:                                   # skip header and TOTAL_BATTERY_MASS
            if recov != 1.0: r[3] = repr(min(1.0, float(r[3]) * recov))
            if coll is not None: r[5] = repr(coll)
        tmp = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, newline="")
        csv.writer(tmp).writerows(rows); tmp.close()
        np.random.seed(42)
        st, _ = lfp.monte_carlo_pci(tmp.name, n_samples=1000, uncertainty_pct=0.05)
        f = st["FINAL_PCI"]; return f["mean"], f["lower_ci"], f["upper_ci"]
    base_csv = LFP_CODE / "PCI" / "pci_material_parameters.csv"
    out = {"LFP": run(base_csv), "LFP solid": run(LFP_CODE / "PCI" / "pci_material_parameters_solid.csv"),
           "S2": {k: run(base_csv, recov=m)[0] for k, m in ((-5, 0.95), (0, 1.0), (5, 1.05))},
           "S3": {k: run(base_csv, coll=c)[0] for k, c in ((70, 0.70), (90, 0.90), (100, 1.00))}}
    rows = [{"case": c, "mean": v[0], "lower_ci": v[1], "upper_ci": v[2]} for c, v in out.items() if c.startswith("LFP")]
    rows += [{"case": f"{s} {k}", "mean": v} for s in ("S2", "S3") for k, v in out[s].items()]
    pd.DataFrame(rows).to_csv(OUT / "LFP_PCI_clipped_values.csv", index=False)
    _LFP_PCI = out
    return out


# ================================================================== Fig 2
def fig2():
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    TEAL, TEAL_L, GREY, GREY_L = CHEM["NMC 811"]["color"], "#E4F3EF", "#6B6B6B", "#F3F3F3"
    fig = plt.figure(figsize=(FULL, 3.3))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 47); ax.axis("off")

    def box(x, y, w, h, fc, ec, lw=0.9):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8",
                                    fc=fc, ec=ec, lw=lw, zorder=2))

    def head(x, y, text, color="#1A1A1A", size=8.5):
        ax.text(x, y, text, ha="center", va="top", fontsize=size, fontweight="bold", color=color, zorder=3)

    def lines(x, y, rows, size=7.3, dy=2.55, color="#222222", ha="left"):
        for i, r in enumerate(rows):
            ax.text(x, y - i * dy, r, ha=ha, va="top", fontsize=size, color=color, zorder=3)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9,
                                     lw=0.9, color="#333333", zorder=1, shrinkA=0, shrinkB=0))

    # ---- 1. inputs
    box(1, 9, 19.5, 31, GREY_L, GREY)
    head(10.75, 38.6, "System inputs")
    ax.text(10.75, 35.3, "LFP and NMC 811\n87 kWh battery packs", ha="center", va="top", fontsize=7.3, zorder=3)
    lines(2.6, 28.6, ["• Material composition", "• Process and recovery", "   efficiencies", "• Energy requirements",
                      "• Collection and EoL", "   assumptions"])
    ax.text(10.75, 7.6, "GREET 2024, EverBatt 2023,\necoinvent, literature", ha="center", va="top",
            fontsize=6.8, style="italic", color="#444444")

    # ---- 2. indicators
    box(24.5, 3.5, 25, 39.5, TEAL_L, TEAL)
    head(37, 41.6, "Circularity indicators")
    rows = [("PCI", "material flows"), ("CI", "recovery + energy"), ("CEI", "economic value"),
            ("ECPI", "material flows + GHG"), ("M–R–E", "material, EoL, energy")]
    for i, (k, v) in enumerate(rows):
        y = 34.4 - i * 5.4
        box(26.2, y - 2.3, 21.6, 4.6, "white", "#9CCFC4", lw=0.6)
        ax.text(27.4, y, k, ha="left", va="center", fontsize=7.6, fontweight="bold", color=TEAL, zorder=3)
        ax.text(33.6, y, v, ha="left", va="center", fontsize=7.0, zorder=3)
    ax.text(37, 6.6, "Common system boundary and\nharmonized inventory", ha="center", va="center",
            fontsize=6.8, style="italic", color="#444444", zorder=3)

    # ---- 3. analyses
    an = [("Scenario analysis", ["C1  Energy demand ±20 %", "C2  Recovery efficiency ±5 %", "C3  Collection rate 70–100 %"]),
          ("Sensitivity analysis", ["One-at-a-time ±5 % (CI)", "Sobol indices (PCI)"]),
          ("Uncertainty analysis", ["Monte Carlo, 1,000 samples,", "±5 % input variation"])]
    ys, hs = [30.5, 18.0, 6.0], [13.5, 10.5, 10.0]
    for (t, r), y, h in zip(an, ys, hs):
        box(53.5, y, 22, h, "white", GREY)
        head(64.5, y + h - 1.1, t, size=8)
        lines(55.0, y + h - 4.3, r, size=7.0, dy=2.4)
        arrow(49.5, 24.5, 53.5, y + h / 2)

    # ---- 4. interpretation
    box(78.5, 25.5, 21, 15.5, "white", TEAL, lw=1.1)
    head(89.0, 39.6, "ISO 59020 alignment", size=8)
    lines(89.0, 35.6, ["Mapping to core", "circularity indicators", "and indicator", "selection criteria"], size=7.0,
          dy=2.4, ha="center")
    box(78.5, 6, 21, 15.5, TEAL, TEAL)
    head(89.0, 19.6, "Circularity assessment", color="white", size=8)
    lines(89.0, 15.6, ["Indicator comparison,", "dominant drivers and", "chemistry-specific", "interpretation"], size=7.0,
          dy=2.4, ha="center", color="white")
    arrow(75.5, 24.5, 78.5, 33.25); arrow(75.5, 24.5, 78.5, 13.75)
    arrow(89.0, 25.5, 89.0, 21.5)
    arrow(20.5, 24.5, 24.5, 24.5)
    save(fig, "Fig2_framework")

# ================================================================== Fig 3
def fig3():
    df = pd.read_csv(PF / "debug_combined_values_used.csv")
    df["Case"] = df["Case"].replace({"LFP Solid": "LFP solid"})
    lp = lfp_pci_clipped()
    for c in ("LFP", "LFP solid"):
        m = (df.Case == c) & (df.Indicator == "PCI")
        df.loc[m, ["Mean", "CI_Lower", "CI_Upper"]] = lp[c]
    inds = ["PCI", "CI", "CEI", "ECPI", "M", "R", "E"]
    chems = ["NMC 811", "LFP", "LFP solid"]
    w = 0.26
    fig, ax = plt.subplots(figsize=(FULL, 3.6))
    for j, c in enumerate(chems):
        d = df[df.Case == c].set_index("Indicator").loc[inds]
        x = np.arange(len(inds)) + (j - 1) * w
        err = [d.Mean - d.CI_Lower, d.CI_Upper - d.Mean]
        bar(ax, x, d.Mean, w, c, err=err)
        value_labels(ax, x, d.CI_Upper.values, d.Mean.values)
    ax.axvline(3.5, color="#999999", ls="--", lw=0.8)
    ax.text(1.5, 0.93, "Product-level indicators", ha="center", fontsize=9, fontweight="bold")
    ax.text(5.0, 0.93, "M–R–E framework", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(range(len(inds)), inds, fontweight="bold")
    ax.set_ylim(0, 1.0); ax.set_ylabel(YLAB)
    chem_legend(ax, chems, loc="upper left", bbox_to_anchor=(0.0, 0.9), ncol=1)
    save(fig, "Fig3_baseline_indicators")


# ================================================================== Fig 4
def fig4():
    nmc = load_module("pci_nmc", NMC_CODE / "PCI" / "pci_indicator_v2.py")
    lfp = load_module("pci_lfp", LFP_CODE / "PCI" / "pci_indicator_v2.py")
    np.random.seed(42)
    s_n, _ = nmc.monte_carlo_pci(str(NMC_CODE / "PCI" / "pci_material_parameters.csv"), n_samples=1000, uncertainty_pct=0.05)
    np.random.seed(42)
    s_l, _ = lfp.monte_carlo_pci(str(LFP_CODE / "PCI" / "pci_material_parameters.csv"), n_samples=1000, uncertainty_pct=0.05)
    # Total PCI bars use the same product-level values as Fig. 3 / the text, so the two figures agree:
    # NMC 811 from the compiled results, LFP from the clipped LFP PCI run.
    comp = pd.read_csv(PF / "debug_combined_values_used.csv").set_index(["Case", "Indicator"])
    r = comp.loc[("NMC 811", "PCI")]
    s_n["FINAL_PCI"].update({"mean": r.Mean, "lower_ci": r.CI_Lower, "upper_ci": r.CI_Upper})
    lm, ll, lu = lfp_pci_clipped()["LFP"]
    s_l["FINAL_PCI"].update({"mean": lm, "lower_ci": ll, "upper_ci": lu})
    names = {"STL": "Steel", "FINAL_PCI": "Total\nPCI"}
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 3.0), sharey=True,
                             gridspec_kw={"width_ratios": [8, 7], "wspace": 0.08})
    rows = []
    for ax, stats, chem, title in [(axes[0], s_n, "NMC 811", "(a) NMC 811"), (axes[1], s_l, "LFP", "(b) LFP")]:
        keys = [k for k in stats if k != "FINAL_PCI"] + ["FINAL_PCI"]
        x = np.arange(len(keys), dtype=float); x[-1] += 0.4
        for xi, k in zip(x, keys):
            st = stats[k]
            col = TOTAL_COLOR if k == "FINAL_PCI" else CHEM[chem]["color"]
            ax.bar(xi, st["mean"], 0.62, color=col, edgecolor=EDGE, linewidth=0.6,
                   yerr=[[st["mean"] - st["lower_ci"]], [st["upper_ci"] - st["mean"]]], capsize=2.2,
                   error_kw={"elinewidth": 0.8, "capthick": 0.8, "ecolor": EDGE})
            if st["mean"] < 1e-6:
                ax.text(xi, 0.02, "not credited", ha="center", va="bottom", fontsize=7, style="italic", color="#555555", rotation=90)
            else:
                ax.text(xi, st["upper_ci"] + 0.015, f"{st['mean']:.3f}", ha="center", va="bottom", fontsize=7)
            rows.append({"chemistry": chem, "material": k, **{m: st[m] for m in ("mean", "lower_ci", "upper_ci")}})
        ax.axvline(x[-1] - 0.7, color="#999999", ls="--", lw=0.8)
        ax.set_xticks(x, [names.get(k, k) for k in keys], fontweight="bold")
        ax.set_title(title, fontweight="bold")
    axes[0].set_ylim(0, 1.0); axes[0].set_ylabel("PCI\n(0–1, higher = more circular)")
    pd.DataFrame(rows).to_csv(OUT / "Fig4_values.csv", index=False)
    save(fig, "Fig4_PCI_materials")


# ================================================================== Fig 5 & 6
def fig5_6():
    ci = load_module("ci_final", PF / "CI_final.py")
    paths = {"NMC 811": NMC_CODE / "CI" / "ci_parameters.csv",
             "LFP": LFP_CODE / "CI" / "ci_parameters.csv",
             "LFP solid": LFP_CODE / "CI" / "ci_parameters_solid.csv"}
    seeds = {"NMC 811": 42, "LFP": 43, "LFP solid": 44}
    keys = ["steel_ci", "aluminum_ci", "cell_ci", "cumulative_ci"]
    labels = ["Steel", "Aluminum", "Cell", "Total\nCI"]
    w = 0.26
    fig, ax = plt.subplots(figsize=(HALF + 0.6, 3.2))
    rows = []
    for j, c in enumerate(CHEM):
        st, _ = ci.monte_carlo_ci(str(paths[c]), n_samples=1000, uncertainty_pct=0.05, random_seed=seeds[c])
        x = np.arange(4, dtype=float); x[-1] += 0.3; x = x + (j - 1) * w
        m = np.array([st[k]["mean"] for k in keys]); lo = np.array([st[k]["lower_ci"] for k in keys])
        hi = np.array([st[k]["upper_ci"] for k in keys])
        bar(ax, x, m, w, c, err=[m - lo, hi - m])
        value_labels(ax, x, hi, m, size=6.5)
        rows += [{"chemistry": c, "component": k, "mean": a, "lower_ci": b, "upper_ci": d} for k, a, b, d in zip(keys, m, lo, hi)]
    ax.axvline(2.65, color="#999999", ls="--", lw=0.8)
    xt = np.arange(4, dtype=float); xt[-1] += 0.3
    ax.set_xticks(xt, labels, fontweight="bold")
    ax.set_ylim(0, 1.0); ax.set_ylabel("CI\n(0–1, higher = more circular)")
    chem_legend(ax, list(CHEM), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.0, handlelength=1.6)
    pd.DataFrame(rows).to_csv(OUT / "Fig5_values.csv", index=False)
    save(fig, "Fig5_CI_components")

    # ---- Fig 6: sensitivity ranges of cumulative CI
    params = ["recovery_rate", "energy_virgin", "energy_recycling"]
    plabels = ["Recovery rate", r"$E_{vir}$ (virgin production energy)", r"$E_{rec}$ (recycling energy)"]
    data = pd.DataFrame({c: [ci.cumulative_ci_sensitivity_analysis(str(paths[c]), 0.05)[0][p]["range"] for p in params]
                         for c in CHEM}, index=params)
    data.to_csv(OUT / "Fig6_values.csv")
    fig, ax = plt.subplots(figsize=(HALF + 0.6, 2.4))
    ax.grid(False)
    im = ax.imshow(data.T.values, cmap="GnBu", vmin=0, vmax=max(0.06, data.values.max()), aspect="auto")
    for i, c in enumerate(CHEM):
        for j, p in enumerate(params):
            v = data.loc[p, c]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8.5,
                    color="white" if v > 0.035 else "#222222")
    ax.set_xticks(range(3), ["Recovery\nrate", "$E_{vir}$\n(virgin energy)", "$E_{rec}$\n(recycling energy)"])
    ax.set_yticks(range(3), list(CHEM))
    for s in ax.spines.values(): s.set_visible(True)
    cb = fig.colorbar(im, ax=ax, pad=0.03)
    cb.set_label("Change in cumulative CI\n(range for ±5 % input variation)", fontsize=8)
    save(fig, "Fig6_CI_sensitivity")


# ================================================================== Fig 7
def fig7():
    df = pd.read_csv(PF / "combined_sobol_NMC811_LFP_Lithium.csv")
    keep = ["E_rfp", "C_r", "E_ms", "X", "F_r", "C_fp"]
    lab = {"E_rfp": "Efficiency of\nrecycling process", "C_r": "Collected ratio\nfor recycling",
           "E_ms": "Efficiency of\nmaterial separation", "X": "Utility factor",
           "F_r": "Fraction of\nrecycled content", "C_fp": "Fraction of material losses\nrecovered (feedstock prod.)"}
    df = df.set_index("Parameter").loc[keep]
    series = [("NMC811", "S1", "NMC 811", ""), ("NMC811", "ST", "NMC 811", "////"),
              ("LFP", "S1", "LFP", ""), ("LFP", "ST", "LFP", "////")]
    h = 0.19
    fig, ax = plt.subplots(figsize=(FULL, 3.8))
    ax.grid(axis="x", color="#E3E3E3", lw=0.6); ax.grid(axis="y", visible=False)
    y0 = np.arange(len(keep))[::-1].astype(float)
    for k, (pre, idx, chem, hatch) in enumerate(series):
        y = y0 + (1.5 - k) * h
        v = df[f"{pre}_{idx}"].values; e = df[f"{pre}_{idx}_conf"].values
        ax.barh(y, v, h, xerr=e, color=CHEM[chem]["color"], hatch=hatch, edgecolor=EDGE, linewidth=0.6,
                hatchcolor="white" if chem == "NMC 811" else "#3E7F74",
                capsize=1.8, error_kw={"elinewidth": 0.7, "capthick": 0.7, "ecolor": EDGE})
    for yy, (_, r) in zip(y0, df.iterrows()):
        ax.text(max(r["NMC811_S1"], r["LFP_S1"]) + max(r["NMC811_S1_conf"], r["LFP_S1_conf"]) + 0.006, yy,
                f"S1 = {r['NMC811_S1']:.3f}, ST = {r['NMC811_ST']:.3f}", va="center", fontsize=7.5)
    ax.set_yticks(y0, [lab[k] for k in keep])
    ax.set_xlim(0, 0.42); ax.set_xlabel("Sobol index (lithium PCI)")
    handles = [Patch(facecolor=CHEM[c]["color"], hatch=hh, edgecolor=EDGE, linewidth=0.6, label=f"{c} – {i}",
                     hatchcolor="white" if c == "NMC 811" else "#3E7F74")
               for _, i, c, hh in series]
    ax.legend(handles=handles, frameon=False, loc="lower right", ncol=2,
              title="S1 = first-order, ST = total-order", title_fontsize=8)
    save(fig, "Fig7_Sobol_lithium_PCI")


# ================================================================== Fig 8
def fig8():
    sens = load_module("sens_bar", PF / "sensitivity_barplot_NMC_LFP.py")
    files = {"NMC 811": ("csv", {s: NMC_CODE / "sensitivity" / f"{s}_sensitivity_study.csv" for s in ("S1", "S2", "S3")}),
             "LFP": ("xlsx", {s: LFP_CODE / "sensitivity" / f"{s}_sensitivity_study_lfp.xlsx" for s in ("S1", "S2", "S3")})}
    titles = {"S1": "C1\nEnergy demand\n(±20 %)", "S2": "C2\nRecovery efficiency\n(±5 %)",
              "S3": "C3\nCollection rate\n(70–100 %)"}
    studies = sens.STUDIES
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 3.4), sharey=True,
                             gridspec_kw={"width_ratios": [len(s["indicators"]) for s in studies], "wspace": 0.06})
    rows = []
    w = 0.36
    for ax, st in zip(axes, studies):
        for j, chem in enumerate(["NMC 811", "LFP"]):
            ftype, fmap = files[chem]
            scen, data = sens._prepare_sensitivity_data(fmap[st["study_key"]], ftype,
                                                         st["scenario_col_candidates"], st["indicators"])
            scen = np.asarray(scen, dtype=float)
            for i, ind in enumerate(st["indicators"]):
                if ind not in data:
                    continue
                vals = [float(data[ind]["means"][np.argmin(np.abs(scen - s))]) for s in st["scenario_order"]]
                if chem == "LFP" and ind == "PCI" and st["study_key"] in ("S2", "S3"):
                    vals = [lfp_pci_clipped()[st["study_key"]][int(s)] for s in st["scenario_order"]]
                worst, base, best = vals
                x = i + (j - 0.5) * w
                bar(ax, x, base, w, chem)
                ax.plot(x, worst, "v", ms=5, mfc="white", mec=WORST, mew=1.4, zorder=5)
                ax.plot(x, best, "^", ms=5, mfc="white", mec=BEST, mew=1.4, zorder=5)
                rows.append({"scenario": st["scenario_title"], "chemistry": chem, "indicator": ind,
                             "worst": worst, "baseline": base, "best": best})
        ax.set_xticks(range(len(st["indicators"])), st["indicators"], fontweight="bold")
        ax.set_title(titles[st["study_key"]], fontsize=9, fontweight="bold")
        ax.set_xlim(-0.6, len(st["indicators"]) - 0.4)
    for ax in axes[1:]:
        ax.spines["left"].set_visible(False); ax.tick_params(left=False)
    axes[0].set_ylim(0, 0.8); axes[0].set_ylabel(YLAB)
    handles = [Patch(facecolor=CHEM[c]["color"], edgecolor=EDGE, linewidth=0.6, label=f"{c} (baseline)")
               for c in ("NMC 811", "LFP")]
    handles += [Line2D([], [], ls="", marker="v", ms=5, mfc="white", mec=WORST, mew=1.4, label="Worst case"),
                Line2D([], [], ls="", marker="^", ms=5, mfc="white", mec=BEST, mew=1.4, label="Best case")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.07))
    pd.DataFrame(rows).to_csv(OUT / "Fig8_values.csv", index=False)
    save(fig, "Fig8_scenarios")


if __name__ == "__main__":
    fig2(); fig3(); fig4(); fig5_6(); fig7(); fig8()
