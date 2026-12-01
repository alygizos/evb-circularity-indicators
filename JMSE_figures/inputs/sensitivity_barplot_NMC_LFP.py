import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.lines import Line2D

plt.rcParams["font.family"] = "Arial"


# ============================================================
# PATHS
# ============================================================
NMC_DIR = Path(
    r"C:\Users\alygizos\OneDrive - purdue.edu\Aristotelis\CIRCULAR\Research\Publications\Paper 3 - JMSE\Python final\JMSE_NMC811_codes_box\JMSE_NMC811_codes_box\Code [NMC811]\sensitivity"
)

LFP_DIR = Path(
    r"C:\Users\alygizos\OneDrive - purdue.edu\Aristotelis\CIRCULAR\Research\Publications\Paper 3 - JMSE\Python final\JMSE_LFP_codes_box\JMSE_LFP_codes_box\Code\sensitivity"
)

OUT_DIR = Path(
    r"C:\Users\alygizos\OneDrive - purdue.edu\Aristotelis\CIRCULAR\Research\Publications\Paper 3 - JMSE\Python final"
)

OUTFILE = OUT_DIR / "all_scenarios_barplot_nmc_lfp_baseline_with_worst_best.png"


# ============================================================
# COLORS
# ============================================================
chemistry_colors = {
    "NMC811": "#344E6C",
    "LFP": "#89BC8C",
}

scenario_marker_colors = {
    "Worst-case": "#FF7F0E",
    "Best-case": "#00B4D8",
}


# ============================================================
# INPUT FILES
# ============================================================
CHEMISTRIES = {
    "NMC811": {
        "file_type": "csv",
        "files": {
            "S1": NMC_DIR / "S1_sensitivity_study.csv",
            "S2": NMC_DIR / "S2_sensitivity_study.csv",
            "S3": NMC_DIR / "S3_sensitivity_study.csv",
        },
    },
    "LFP": {
        "file_type": "xlsx",
        "files": {
            "S1": LFP_DIR / "S1_sensitivity_study_lfp.xlsx",
            "S2": LFP_DIR / "S2_sensitivity_study_lfp.xlsx",
            "S3": LFP_DIR / "S3_sensitivity_study_lfp.xlsx",
        },
    },
}


# ============================================================
# STUDY DEFINITIONS
# ============================================================
STUDIES = [
    {
        "study_key": "S1",
        "scenario_col_candidates": [
            "Recycling Energy Change (%)",
            "CI Change (%)",
        ],
        "indicators": ["CI", "E"],
        "scenario_title": "C1",
        # Worst, Baseline, Best
        "scenario_order": [20, 0, -20],
    },
    {
        "study_key": "S2",
        "scenario_col_candidates": [
            "Recovery Efficiency Change (%)",
            "Change (%)",
        ],
        "indicators": ["PCI", "CI", "CEI", "ECPI", "M"],
        "scenario_title": "C2",
        # Worst, Baseline, Best
        "scenario_order": [-5, 0, 5],
    },
    {
        "study_key": "S3",
        "scenario_col_candidates": [
            "Collection Efficiency (%)",
        ],
        "indicators": ["PCI", "ECPI", "CEI", "M", "R", "E"],
        "scenario_title": "C3",
        # Worst, Baseline, Best
        "scenario_order": [70, 90, 100],
    },
]


# ============================================================
# DATA READING FUNCTIONS
# ============================================================
def read_sensitivity_file(path, file_type):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    if file_type == "csv":
        return pd.read_csv(path)

    if file_type == "xlsx":
        return pd.read_excel(path, sheet_name="Sheet1")

    raise ValueError(f"Unsupported file type: {file_type}")


def find_scenario_column(df, candidates):
    for col in candidates:
        if col in df.columns:
            return col

    raise KeyError(
        "Could not find scenario column.\n"
        f"Tried: {candidates}\n"
        f"Available columns: {list(df.columns)}"
    )


def _prepare_sensitivity_data(file_path, file_type, scenario_col_candidates, indicators):
    df = read_sensitivity_file(file_path, file_type)

    scenario_col = find_scenario_column(df, scenario_col_candidates)
    scenarios = df[scenario_col].values

    data = {}

    for ind in indicators:
        mean_col = f"{ind} Mean"

        if mean_col not in df.columns:
            continue

        means = df[mean_col].values

        data[ind] = {
            "means": means,
        }

    return scenarios, data


# ============================================================
# MAIN PLOT
# ============================================================
def plot_one_combined_baseline_with_worst_best(
    outfile=OUTFILE,
    bar_width=0.22,
    indicator_gap=0.95,
    scenario_gap=0.65,
    show_values=True,
):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(13, 9))

    chemistries = ["NMC811", "LFP"]

    x_positions = []
    x_labels = []
    group_centers = []
    group_boundaries = []

    current_x = 0
    global_max = 0

    for study_idx, cfg in enumerate(STUDIES):
        group_start = current_x
        study_key = cfg["study_key"]

        prepared = {}

        for chem in chemistries:
            chem_cfg = CHEMISTRIES[chem]

            scenarios_raw, data_raw = _prepare_sensitivity_data(
                file_path=chem_cfg["files"][study_key],
                file_type=chem_cfg["file_type"],
                scenario_col_candidates=cfg["scenario_col_candidates"],
                indicators=cfg["indicators"],
            )

            order_vals = np.array(cfg["scenario_order"], dtype=float)
            scenarios_raw = scenarios_raw.astype(float)

            idx = []

            for s in order_vals:
                matches = np.where(np.isclose(scenarios_raw, s))[0]

                if len(matches) == 0:
                    raise ValueError(
                        f"Scenario value {s} not found for {chem} {study_key}.\n"
                        f"Available values: {scenarios_raw}"
                    )

                idx.append(matches[0])

            for ind in data_raw:
                values = np.asarray(data_raw[ind]["means"], dtype=float)
                data_raw[ind]["ordered"] = values[idx]

            prepared[chem] = data_raw

        for ind in cfg["indicators"]:
            x_positions.append(current_x)
            x_labels.append(ind)

            for chem_idx, chem in enumerate(chemistries):
                if ind not in prepared[chem]:
                    continue

                values = prepared[chem][ind]["ordered"]

                worst_value = values[0]
                baseline_value = values[1]
                best_value = values[2]

                global_max = max(
                    global_max,
                    worst_value,
                    baseline_value,
                    best_value,
                )

                offset = (chem_idx - 0.5) * bar_width
                x = current_x + offset

                # Baseline bar
                ax.bar(
                    x,
                    baseline_value,
                    width=bar_width,
                    color=chemistry_colors[chem],
                    edgecolor="black",
                    linewidth=1.0,
                    label=chem if (study_idx == 0 and ind == cfg["indicators"][0]) else None,
                )

                # Worst-case marker: hollow circle
                ax.scatter(
                    x,
                    worst_value,
                    marker="o",
                    s=85,
                    facecolors="none",
                    edgecolors=scenario_marker_colors["Worst-case"],
                    linewidth=1.9,
                    zorder=5,
                )

                # Best-case marker: hollow circle
                ax.scatter(
                    x,
                    best_value,
                    marker="o",
                    s=85,
                    facecolors="none",
                    edgecolors=scenario_marker_colors["Best-case"],
                    linewidth=1.9,
                    zorder=5,
                )

                # Baseline value label
                if show_values:
                    ax.text(
                        x,
                        baseline_value + 0.018,
                        f"{baseline_value:.3f}",
                        ha="center",
                        va="bottom",
                        rotation=90,
                        fontsize=14,
                        fontweight="bold",
                    )

            current_x += indicator_gap

        group_end = current_x - indicator_gap
        group_centers.append((group_start + group_end) / 2)

        if study_idx < len(STUDIES) - 1:
            group_boundaries.append(current_x + scenario_gap / 2 - indicator_gap / 2)
            current_x += scenario_gap

    # ========================================================
    # X-axis
    # ========================================================
    ax.set_xticks(x_positions)
    ax.set_xticklabels(
        x_labels,
        fontsize=14,
        fontweight="bold",
    )

    ymax = global_max * 1.22
    ax.set_ylim(0, ymax)

    # S1 / S2 / S3 labels
    for center, cfg in zip(group_centers, STUDIES):
        ax.text(
            center,
            ymax * 1.02,
            cfg["scenario_title"],
            ha="center",
            va="bottom",
            fontsize=14,
            fontweight="bold",
        )

    # Separators between S1, S2, S3
    for boundary in group_boundaries:
        ax.axvline(
            boundary,
            color="gray",
            linestyle="--",
            linewidth=1.5,
            alpha=0.4,
        )

    # ========================================================
    # Labels
    # ========================================================
    ax.set_ylabel(
        "Indicator value",
        fontsize=14,
        fontweight="bold",
    )

    ax.set_xlabel(
        "Circularity indicator",
        fontsize=14,
        fontweight="bold",
    )

    # ========================================================
    # Horizontal grey grid lines only
    # ========================================================
    ax.set_axisbelow(True)

    ax.yaxis.grid(
        True,
        color="grey",
        linestyle="-",
        linewidth=0.6,
        alpha=0.35,
    )

    ax.xaxis.grid(False)

    # ========================================================
    # Legends
    # ========================================================
    chemistry_handles = [
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor=chemistry_colors[chem],
            edgecolor="black",
            linewidth=1.0,
            label=chem,
        )
        for chem in chemistries
    ]

    scenario_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="none",
            markeredgecolor=scenario_marker_colors["Worst-case"],
            markeredgewidth=1.9,
            markersize=9,
            label="Worst-case",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="none",
            markeredgecolor=scenario_marker_colors["Best-case"],
            markeredgewidth=1.9,
            markersize=9,
            label="Best-case",
        ),
    ]

    legend1 = ax.legend(
        handles=chemistry_handles,
        loc="upper center",
        bbox_to_anchor=(0.38, -0.13),
        ncol=2,
        frameon=False,
        fontsize=14,
        title="Chemistry",
        title_fontsize=14,
    )

    legend2 = ax.legend(
        handles=scenario_handles,
        loc="upper center",
        bbox_to_anchor=(0.72, -0.13),
        ncol=2,
        frameon=False,
        fontsize=14,
        title="Sensitivity",
        title_fontsize=14,
    )

    ax.add_artist(legend1)

    # ========================================================
    # Frame
    # ========================================================
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)
        spine.set_color("lightgrey")

    fig.tight_layout()

    fig.savefig(
        outfile,
        dpi=800,
        bbox_inches="tight",
    )

    print(f"Figure saved to: {outfile}")

    return fig, ax


if __name__ == "__main__":
    plot_one_combined_baseline_with_worst_best(
        outfile=OUTFILE,
        show_values=False,
    )