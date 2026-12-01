"""
NMC 811 vs LFP vs LFP Solid CI Component Comparison Plot
+ Cumulative CI Heatmap Sensitivity Plot

Creates:
1. Grouped CI comparison plot:
   STL, Al, Cell, Final CI

2. One cumulative CI heatmap sensitivity plot:
   NMC 811 vs LFP vs LFP Solid

Reads:
- NMC 811: ci_parameters.csv
- LFP: ci_parameters_lfp.csv
- LFP Solid: ci_parameters_solid.csv
"""

import os
import csv
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.patches as mpatches
from pathlib import Path


# ============================================================
# USER STYLE SETTINGS
# Change colors and hatches here only
# ============================================================

BATTERY_STYLES = {
    'NMC 811': {
        'bar_color': '#149A9A',
        'bar_hatch': '',
    },
    'LFP': {
        'bar_color': '#9AD5C4',
        'bar_hatch': '',
    },
    'LFP Solid': {
        'bar_color': '#D5EFD9',
        'bar_hatch': '',
    }
}

# Sustainability-oriented heatmap color palette
# Other good options:
# cmap='YlGnBu'
# cmap='Greens'
# cmap='viridis'
HEATMAP_CMAP = 'YlGnBu'


# ============================================================
# BASIC CI FUNCTION
# ============================================================

def compute_ci_cullen(alpha=None, beta=None,
                      recovered_eol=None, total_demand=None,
                      energy_recovery=None, energy_primary=None):
    """
    Cullen Circularity Index formulation.
    CI = alpha * beta, clipped to [0, 1].
    """

    if alpha is None:
        if recovered_eol is None or total_demand in (None, 0):
            raise ValueError("Provide either alpha or recovered_eol and total_demand.")
        alpha = recovered_eol / total_demand

    if beta is None:
        if energy_recovery is None or energy_primary in (None, 0):
            raise ValueError("Provide either beta or energy_recovery and energy_primary.")
        beta = 1 - (energy_recovery / energy_primary)

    ci = alpha * beta

    return max(0.0, min(ci, 1.0))


# ============================================================
# CSV LOADING
# ============================================================

def load_parameters_from_csv(csv_path):
    """
    Load CI parameters from CSV file.
    """

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    parameters = {}

    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)

        for row in reader:
            material = row['material']

            if material.startswith('#'):
                continue

            params = {}

            for key, value in row.items():
                if key == 'material':
                    continue

                if value.strip() == '':
                    params[key] = None
                else:
                    try:
                        params[key] = float(value)
                    except ValueError:
                        params[key] = value

            parameters[material] = params

    return parameters


def get_cell_materials_data_from_params(params):
    """
    Extract cell material data from loaded parameter dictionary.
    """

    materials_data = []

    for material_name, data in params.items():

        if material_name.startswith('cell_material_'):

            short_name = material_name.replace('cell_material_', '')

            materials_data.append({
                'name': short_name,
                'mass_kg': data['mass'],
                'energy_primary': data['energy_virgin'],
                'recovery_rate': data['recovery_rate']
            })

    return materials_data


def get_cell_materials_data_from_csv(csv_path):
    """
    Extract cell material data from CSV.
    """

    params = load_parameters_from_csv(csv_path)
    return get_cell_materials_data_from_params(params)


# ============================================================
# CI CALCULATIONS
# ============================================================

def compute_ci_steel(mass, recovery_rate, energy_virgin, energy_recycling):
    alpha = recovery_rate
    beta = 1 - (energy_recycling / energy_virgin)
    return compute_ci_cullen(alpha=alpha, beta=beta)


def compute_ci_aluminum(mass, recovery_rate, energy_virgin, energy_recycling):
    alpha = recovery_rate
    beta = 1 - (energy_recycling / energy_virgin)
    return compute_ci_cullen(alpha=alpha, beta=beta)


def compute_ci_cell_method1(total_cell_mass,
                            total_energy_raw,
                            total_energy_recycling,
                            total_recovered):
    alpha = total_recovered / total_cell_mass
    beta = 1 - (total_energy_recycling / total_energy_raw)
    return compute_ci_cullen(alpha=alpha, beta=beta)


def compute_all_ci_from_params(params):
    """
    Compute steel, aluminum, cell, and final cumulative CI from parameter dictionary.
    """

    steel_data = params['steel']
    aluminum_data = params['aluminum']
    cell_data = params['cell_total']

    materials_data = get_cell_materials_data_from_params(params)

    steel_ci = compute_ci_steel(
        mass=steel_data['mass'],
        recovery_rate=steel_data['recovery_rate'],
        energy_virgin=steel_data['energy_virgin'],
        energy_recycling=steel_data['energy_recycling']
    )

    aluminum_ci = compute_ci_aluminum(
        mass=aluminum_data['mass'],
        recovery_rate=aluminum_data['recovery_rate'],
        energy_virgin=aluminum_data['energy_virgin'],
        energy_recycling=aluminum_data['energy_recycling']
    )

    total_recovered = sum(
        mat['mass_kg'] * mat['recovery_rate']
        for mat in materials_data
    )

    total_cell_energy_virgin = sum(
        mat['mass_kg'] * mat['energy_primary']
        for mat in materials_data
    )

    total_cell_energy_recycling = (
        cell_data['mass'] * cell_data['energy_recycling']
    )

    cell_ci = compute_ci_cell_method1(
        total_cell_mass=cell_data['mass'],
        total_energy_raw=total_cell_energy_virgin,
        total_energy_recycling=total_cell_energy_recycling,
        total_recovered=total_recovered
    )

    total_mass = (
        steel_data['mass'] +
        aluminum_data['mass'] +
        cell_data['mass']
    )

    cumulative_ci = (
        steel_ci * steel_data['mass'] +
        aluminum_ci * aluminum_data['mass'] +
        cell_ci * cell_data['mass']
    ) / total_mass

    return {
        'steel_ci': steel_ci,
        'aluminum_ci': aluminum_ci,
        'cell_ci': cell_ci,
        'cumulative_ci': cumulative_ci
    }


def compute_all_ci_from_csv(csv_path):
    """
    Compute steel, aluminum, cell, and final cumulative CI from CSV.
    """

    params = load_parameters_from_csv(csv_path)
    results = compute_all_ci_from_params(params)
    results['parameters'] = params

    return results


# ============================================================
# MONTE CARLO
# ============================================================

def monte_carlo_ci(csv_path,
                   n_samples=1000,
                   uncertainty_pct=0.05,
                   confidence_level=0.95,
                   random_seed=None):
    """
    Perform Monte Carlo simulation for CI uncertainty analysis.
    """

    if random_seed is not None:
        np.random.seed(random_seed)

    base_params = load_parameters_from_csv(csv_path)

    mc_results = {
        'steel_ci': [],
        'aluminum_ci': [],
        'cell_ci': [],
        'cumulative_ci': []
    }

    for _ in range(n_samples):

        perturbed_params = copy.deepcopy(base_params)

        # Steel and aluminum perturbation
        for material_key in ['steel', 'aluminum']:

            for key, value in base_params[material_key].items():

                if value is not None and key in ['recovery_rate', 'energy_virgin', 'energy_recycling']:

                    std_dev = abs(value * uncertainty_pct)
                    perturbed = np.random.normal(value, std_dev)

                    if key == 'recovery_rate':
                        perturbed = np.clip(perturbed, 0, 1)
                    else:
                        perturbed = max(0.001, perturbed)

                    perturbed_params[material_key][key] = perturbed

        # Cell material perturbation
        for material_key in list(base_params.keys()):

            if material_key.startswith('cell_material_'):

                for key, value in base_params[material_key].items():

                    if value is not None and key in ['recovery_rate', 'energy_virgin']:

                        std_dev = abs(value * uncertainty_pct)
                        perturbed = np.random.normal(value, std_dev)

                        if key == 'recovery_rate':
                            perturbed = np.clip(perturbed, 0, 1)
                        else:
                            perturbed = max(0.001, perturbed)

                        perturbed_params[material_key][key] = perturbed

        # Cell total recycling energy perturbation
        value = base_params['cell_total']['energy_recycling']
        std_dev = abs(value * uncertainty_pct)

        perturbed_params['cell_total']['energy_recycling'] = max(
            0.001,
            np.random.normal(value, std_dev)
        )

        results = compute_all_ci_from_params(perturbed_params)

        mc_results['steel_ci'].append(results['steel_ci'])
        mc_results['aluminum_ci'].append(results['aluminum_ci'])
        mc_results['cell_ci'].append(results['cell_ci'])
        mc_results['cumulative_ci'].append(results['cumulative_ci'])

    alpha = 1 - confidence_level
    stats = {}

    for key, values in mc_results.items():

        values_array = np.array(values)

        mean_val = np.mean(values_array)
        std_val = np.std(values_array)
        lower_ci = np.percentile(values_array, alpha / 2 * 100)
        upper_ci = np.percentile(values_array, (1 - alpha / 2) * 100)

        stats[key] = {
            'mean': mean_val,
            'std': std_val,
            'lower_ci': lower_ci,
            'upper_ci': upper_ci,
            'error_bar': (mean_val - lower_ci, upper_ci - mean_val)
        }

    return stats, mc_results


# ============================================================
# GROUPED COMPARISON PLOT
# ============================================================

def plot_ci_three_case_comparison(
        nmc_csv_path,
        lfp_csv_path,
        lfp_solid_csv_path,
        save_path='ci_NMC811_LFP_LFPSolid_comparison.png',
        n_samples=1000,
        uncertainty_pct=0.05,
        dpi=800,
        figsize=(11, 9),
        random_seed=42):
    """
    Create grouped comparison plot for NMC 811, LFP, and LFP Solid CI components.
    """

    print("\n" + "=" * 70)
    print("RUNNING NMC 811 MONTE CARLO")
    print("=" * 70)
    print(f"NMC 811 file: {nmc_csv_path}")

    nmc_stats, _ = monte_carlo_ci(
        csv_path=nmc_csv_path,
        n_samples=n_samples,
        uncertainty_pct=uncertainty_pct,
        random_seed=random_seed
    )

    print("\n" + "=" * 70)
    print("RUNNING LFP MONTE CARLO")
    print("=" * 70)
    print(f"LFP file: {lfp_csv_path}")

    lfp_stats, _ = monte_carlo_ci(
        csv_path=lfp_csv_path,
        n_samples=n_samples,
        uncertainty_pct=uncertainty_pct,
        random_seed=random_seed + 1 if random_seed is not None else None
    )

    print("\n" + "=" * 70)
    print("RUNNING LFP SOLID MONTE CARLO")
    print("=" * 70)
    print(f"LFP Solid file: {lfp_solid_csv_path}")

    lfp_solid_stats, _ = monte_carlo_ci(
        csv_path=lfp_solid_csv_path,
        n_samples=n_samples,
        uncertainty_pct=uncertainty_pct,
        random_seed=random_seed + 2 if random_seed is not None else None
    )

    sns.set_style("whitegrid")
    sns.set_context("paper", font_scale=1.5)
    plt.rcParams['font.family'] = 'Arial'

    fig, ax = plt.subplots(figsize=figsize)

    categories = ['STL', 'Al', 'Cell', 'Final CI']
    keys = ['steel_ci', 'aluminum_ci', 'cell_ci', 'cumulative_ci']

    x_pos = np.arange(len(categories), dtype=float)

    bar_width = 0.16
    bar_gap = 0.04

    case_settings = {
        'NMC 811': {
            'stats': nmc_stats,
            'offset': -(bar_width + bar_gap),
            'color': BATTERY_STYLES['NMC 811']['bar_color'],
            'hatch': BATTERY_STYLES['NMC 811']['bar_hatch'],
            'label': 'NMC 811',
            'label_x_offset': -0.015
        },
        'LFP': {
            'stats': lfp_stats,
            'offset': 0,
            'color': BATTERY_STYLES['LFP']['bar_color'],
            'hatch': BATTERY_STYLES['LFP']['bar_hatch'],
            'label': 'LFP',
            'label_x_offset': 0.015
        },
        'LFP Solid': {
            'stats': lfp_solid_stats,
            'offset': +(bar_width + bar_gap),
            'color': BATTERY_STYLES['LFP Solid']['bar_color'],
            'hatch': BATTERY_STYLES['LFP Solid']['bar_hatch'],
            'label': 'LFP Solid',
            'label_x_offset': 0.055
        }
    }

    all_upper_bounds = []

    for case, settings in case_settings.items():

        stats = settings['stats']

        means = np.array([stats[k]['mean'] for k in keys])
        errors_lower = np.array([stats[k]['error_bar'][0] for k in keys])
        errors_upper = np.array([stats[k]['error_bar'][1] for k in keys])

        all_upper_bounds.extend(means + errors_upper)

        positions = x_pos + settings['offset']

        bars = ax.bar(
            positions,
            means,
            width=bar_width,
            color=settings['color'],
            edgecolor='black',
            linewidth=1.5,
            alpha=1,
            hatch=settings['hatch'],
            label=settings['label']
        )

        ax.errorbar(
            positions,
            means,
            yerr=[errors_lower, errors_upper],
            fmt='none',
            ecolor='black',
            capsize=4,
            capthick=1,
            linewidth=1,
            zorder=10
        )

        # Value labels with 3 decimals
        for i, bar in enumerate(bars):

            height = bar.get_height()

            ax.text(
                bar.get_x() + bar.get_width() / 2 + settings['label_x_offset'],
                height + errors_upper[i] + 0.015,
                f"{means[i]:.3f}",
                ha='center',
                va='bottom',
                fontsize=12,
                fontweight='bold',
                rotation=45
            )

    # Vertical separator before Final CI
    sep_x = x_pos[-2] + 0.5

    ax.axvline(
        sep_x,
        color='grey',
        linestyle=(0, (4, 4)),
        linewidth=1.2,
        alpha=0.55,
        zorder=0
    )

    ax.set_ylabel('CI', fontsize=14, fontweight='bold')

    ax.set_xticks(x_pos)
    ax.set_xticklabels(
        categories,
        rotation=0,
        fontweight='bold',
        fontsize=14
    )

    ax.tick_params(axis='y', labelsize=14)

    y_max = max(all_upper_bounds) * 1.28
    ax.set_ylim(0, y_max)

    legend_handles = [
        mpatches.Patch(
            facecolor=BATTERY_STYLES['NMC 811']['bar_color'],
            edgecolor='black',
            linewidth=1,
            hatch=BATTERY_STYLES['NMC 811']['bar_hatch'],
            label='NMC 811'
        ),
        mpatches.Patch(
            facecolor=BATTERY_STYLES['LFP']['bar_color'],
            edgecolor='black',
            linewidth=1,
            hatch=BATTERY_STYLES['LFP']['bar_hatch'],
            label='LFP'
        ),
        mpatches.Patch(
            facecolor=BATTERY_STYLES['LFP Solid']['bar_color'],
            edgecolor='black',
            linewidth=1,
            hatch=BATTERY_STYLES['LFP Solid']['bar_hatch'],
            label='LFP Solid'
        )
    ]

    ax.legend(
        handles=legend_handles,
        title='Battery Chemistry',
        fontsize=14,
        title_fontsize=14,
        frameon=True,
        edgecolor='black'
    )

    ax.grid(True, axis='y', color='#E0E0E0', linestyle='-', linewidth=0.5)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)
        spine.set_color("grey")

    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight')

    print(f"\nComparison CI plot saved to: {save_path}")

    plt.show()

    print("\n" + "=" * 70)
    print("NMC 811 vs LFP vs LFP SOLID CI COMPARISON RESULTS")
    print("=" * 70)

    for cat, key in zip(categories, keys):

        nmc = nmc_stats[key]
        lfp = lfp_stats[key]
        solid = lfp_solid_stats[key]

        print(f"\n{cat}:")
        print(f"  NMC 811 Mean:   {nmc['mean']:.3f} | 95% CI: [{nmc['lower_ci']:.3f}, {nmc['upper_ci']:.3f}]")
        print(f"  LFP Mean:       {lfp['mean']:.3f} | 95% CI: [{lfp['lower_ci']:.3f}, {lfp['upper_ci']:.3f}]")
        print(f"  LFP Solid Mean: {solid['mean']:.3f} | 95% CI: [{solid['lower_ci']:.3f}, {solid['upper_ci']:.3f}]")

    print("=" * 70)

    return fig, ax, nmc_stats, lfp_stats, lfp_solid_stats


# ============================================================
# CUMULATIVE CI SENSITIVITY ANALYSIS
# ============================================================

def cumulative_ci_sensitivity_analysis(csv_path, variation_pct=0.05):
    """
    Sensitivity analysis for cumulative CI.

    Parameters varied:
    - recovery_rate
    - energy_virgin
    - energy_recycling

    Returns impact ranges:
    range = abs(CI_high - CI_low)
    """

    base_params = load_parameters_from_csv(csv_path)
    base_results = compute_all_ci_from_params(base_params)

    base_ci = base_results['cumulative_ci']
    param_names = ['recovery_rate', 'energy_virgin', 'energy_recycling']

    impacts = {}

    for param in param_names:

        steel_base = base_params['steel']
        al_base = base_params['aluminum']
        cell_base = base_params['cell_total']
        materials_data = get_cell_materials_data_from_params(base_params)

        # ====================================================
        # HIGH VARIATION
        # ====================================================

        steel_high = steel_base.copy()
        al_high = al_base.copy()
        cell_high = cell_base.copy()

        if param in steel_high and steel_high[param] is not None:
            if param == 'recovery_rate':
                steel_high[param] = np.clip(
                    steel_high[param] * (1 + variation_pct), 0, 1
                )
            else:
                steel_high[param] = max(
                    0.001,
                    steel_high[param] * (1 + variation_pct)
                )

        if param in al_high and al_high[param] is not None:
            if param == 'recovery_rate':
                al_high[param] = np.clip(
                    al_high[param] * (1 + variation_pct), 0, 1
                )
            else:
                al_high[param] = max(
                    0.001,
                    al_high[param] * (1 + variation_pct)
                )

        if param == 'energy_recycling':
            cell_high['energy_recycling'] = max(
                0.001,
                cell_high['energy_recycling'] * (1 + variation_pct)
            )

        materials_high = []

        for mat in materials_data:

            mat_high = mat.copy()

            if param == 'recovery_rate':
                mat_high['recovery_rate'] = np.clip(
                    mat_high['recovery_rate'] * (1 + variation_pct), 0, 1
                )

            elif param == 'energy_virgin':
                mat_high['energy_primary'] = max(
                    0.001,
                    mat_high['energy_primary'] * (1 + variation_pct)
                )

            materials_high.append(mat_high)

        steel_ci_high = compute_ci_steel(
            mass=steel_high['mass'],
            recovery_rate=steel_high['recovery_rate'],
            energy_virgin=steel_high['energy_virgin'],
            energy_recycling=steel_high['energy_recycling']
        )

        aluminum_ci_high = compute_ci_aluminum(
            mass=al_high['mass'],
            recovery_rate=al_high['recovery_rate'],
            energy_virgin=al_high['energy_virgin'],
            energy_recycling=al_high['energy_recycling']
        )

        total_recovered_high = sum(
            mat['mass_kg'] * mat['recovery_rate']
            for mat in materials_high
        )

        total_cell_energy_virgin_high = sum(
            mat['mass_kg'] * mat['energy_primary']
            for mat in materials_high
        )

        total_cell_energy_recycling_high = (
            cell_high['mass'] * cell_high['energy_recycling']
        )

        cell_ci_high = compute_ci_cell_method1(
            total_cell_mass=cell_high['mass'],
            total_energy_raw=total_cell_energy_virgin_high,
            total_energy_recycling=total_cell_energy_recycling_high,
            total_recovered=total_recovered_high
        )

        total_mass_high = (
            steel_high['mass'] +
            al_high['mass'] +
            cell_high['mass']
        )

        ci_high = (
            steel_ci_high * steel_high['mass'] +
            aluminum_ci_high * al_high['mass'] +
            cell_ci_high * cell_high['mass']
        ) / total_mass_high

        # ====================================================
        # LOW VARIATION
        # ====================================================

        steel_low = steel_base.copy()
        al_low = al_base.copy()
        cell_low = cell_base.copy()

        if param in steel_low and steel_low[param] is not None:
            if param == 'recovery_rate':
                steel_low[param] = np.clip(
                    steel_low[param] * (1 - variation_pct), 0, 1
                )
            else:
                steel_low[param] = max(
                    0.001,
                    steel_low[param] * (1 - variation_pct)
                )

        if param in al_low and al_low[param] is not None:
            if param == 'recovery_rate':
                al_low[param] = np.clip(
                    al_low[param] * (1 - variation_pct), 0, 1
                )
            else:
                al_low[param] = max(
                    0.001,
                    al_low[param] * (1 - variation_pct)
                )

        if param == 'energy_recycling':
            cell_low['energy_recycling'] = max(
                0.001,
                cell_low['energy_recycling'] * (1 - variation_pct)
            )

        materials_low = []

        for mat in materials_data:

            mat_low = mat.copy()

            if param == 'recovery_rate':
                mat_low['recovery_rate'] = np.clip(
                    mat_low['recovery_rate'] * (1 - variation_pct), 0, 1
                )

            elif param == 'energy_virgin':
                mat_low['energy_primary'] = max(
                    0.001,
                    mat_low['energy_primary'] * (1 - variation_pct)
                )

            materials_low.append(mat_low)

        steel_ci_low = compute_ci_steel(
            mass=steel_low['mass'],
            recovery_rate=steel_low['recovery_rate'],
            energy_virgin=steel_low['energy_virgin'],
            energy_recycling=steel_low['energy_recycling']
        )

        aluminum_ci_low = compute_ci_aluminum(
            mass=al_low['mass'],
            recovery_rate=al_low['recovery_rate'],
            energy_virgin=al_low['energy_virgin'],
            energy_recycling=al_low['energy_recycling']
        )

        total_recovered_low = sum(
            mat['mass_kg'] * mat['recovery_rate']
            for mat in materials_low
        )

        total_cell_energy_virgin_low = sum(
            mat['mass_kg'] * mat['energy_primary']
            for mat in materials_low
        )

        total_cell_energy_recycling_low = (
            cell_low['mass'] * cell_low['energy_recycling']
        )

        cell_ci_low = compute_ci_cell_method1(
            total_cell_mass=cell_low['mass'],
            total_energy_raw=total_cell_energy_virgin_low,
            total_energy_recycling=total_cell_energy_recycling_low,
            total_recovered=total_recovered_low
        )

        total_mass_low = (
            steel_low['mass'] +
            al_low['mass'] +
            cell_low['mass']
        )

        ci_low = (
            steel_ci_low * steel_low['mass'] +
            aluminum_ci_low * al_low['mass'] +
            cell_ci_low * cell_low['mass']
        ) / total_mass_low

        impacts[param] = {
            'base': base_ci,
            'low': ci_low,
            'high': ci_high,
            'impact_low': ci_low - base_ci,
            'impact_high': ci_high - base_ci,
            'range': abs(ci_high - ci_low)
        }

    return impacts, base_ci


# ============================================================
# HEATMAP PLOTTING
# ============================================================

def format_parameter_label(param):
    """
    Format parameter labels for heatmap.
    """

    label_map = {
        'recovery_rate': 'Recovery Rate',
        'energy_virgin': r'$E_{vir}$',
        'energy_recycling': r'$E_{rec}$'
    }

    return label_map.get(param, param.replace('_', ' ').title())


def plot_cumulative_ci_heatmap_three_case_comparison(
        nmc_csv_path,
        lfp_csv_path,
        lfp_solid_csv_path,
        save_path,
        variation_pct=0.05,
        dpi=800,
        figsize=(11,9),
        cmap=HEATMAP_CMAP):
    """
    Create heatmap for cumulative CI sensitivity.

    Rows = battery chemistry
    Columns = varied parameters
    Cell value = sensitivity range = abs(CI_high - CI_low)
    """

    sns.set_style("white")
    sns.set_context("paper", font_scale=1.5)
    plt.rcParams['font.family'] = 'Arial'

    # Run sensitivity analysis
    nmc_impacts, nmc_base = cumulative_ci_sensitivity_analysis(
        csv_path=nmc_csv_path,
        variation_pct=variation_pct
    )

    lfp_impacts, lfp_base = cumulative_ci_sensitivity_analysis(
        csv_path=lfp_csv_path,
        variation_pct=variation_pct
    )

    solid_impacts, solid_base = cumulative_ci_sensitivity_analysis(
        csv_path=lfp_solid_csv_path,
        variation_pct=variation_pct
    )

    param_order = ['recovery_rate', 'energy_virgin', 'energy_recycling']

    heatmap_data = pd.DataFrame(
        data=[
            [nmc_impacts[param]['range'] for param in param_order],
            [lfp_impacts[param]['range'] for param in param_order],
            [solid_impacts[param]['range'] for param in param_order],
        ],
        index=['NMC 811', 'LFP', 'LFP Solid'],
        columns=[format_parameter_label(param) for param in param_order]
    )

    fig, ax = plt.subplots(figsize=figsize)

    sns.heatmap(
        heatmap_data,
        ax=ax,
        cmap=cmap,
        annot=True,
        fmt=".3f",
        linewidths=1.0,
        linecolor='white',
        cbar_kws={
            'label': 'Sensitivity Range'
        },
        square=False
    )

    ax.set_xlabel(
        'Parameter',
        fontsize=14,
        fontweight='bold',
        labelpad=12
    )

    ax.set_ylabel(
        'Battery Chemistry',
        fontsize=14,
        fontweight='bold',
        labelpad=12
    )

    ax.set_xticklabels(
        ax.get_xticklabels(),
        rotation=0,
        fontsize=13,
        
    )

    ax.set_yticklabels(
        ax.get_yticklabels(),
        rotation=0,
        fontsize=13,
        
    )

    # Colorbar formatting
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=13)
    cbar.set_label(
        'Sensitivity Range',
        fontsize=13,
        fontweight='bold',
        labelpad=12
    )

    # Frame
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)
        spine.set_color('grey')

    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight')

    print("\n" + "=" * 70)
    print("CUMULATIVE CI HEATMAP SENSITIVITY RESULTS")
    print("=" * 70)
    print(f"NMC 811 Base CI:   {nmc_base:.6f}")
    print(f"LFP Base CI:       {lfp_base:.6f}")
    print(f"LFP Solid Base CI: {solid_base:.6f}")
    print("=" * 70)
    print(f"\nHeatmap saved to: {save_path}")

    plt.show()

    return fig, ax, heatmap_data


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    # Folder where this comparison script is located
    script_dir = Path(__file__).resolve().parent

    # ========================================================
    # FILE PATHS
    # ========================================================

    # NMC 811 CI parameter file
    nmc_csv_path = r"C:\Users\alygizos\OneDrive - purdue.edu\Aristotelis\CIRCULAR\Research\Publications\Paper 3 - JMSE\Python result files\ci_parameters.csv"

    # LFP CI parameter file
    lfp_csv_path = r"C:\Users\alygizos\OneDrive - purdue.edu\Aristotelis\CIRCULAR\Research\Publications\Paper 3 - JMSE\Python final\JMSE_LFP_codes_box\JMSE_LFP_codes_box\Code\CI\ci_parameters_lfp.csv"

    # LFP Solid CI parameter file
    lfp_solid_csv_path = r"C:\Users\alygizos\OneDrive - purdue.edu\Aristotelis\CIRCULAR\Research\Publications\Paper 3 - JMSE\Python final\JMSE_LFP_codes_box\JMSE_LFP_codes_box\Code\CI\ci_parameters_solid.csv"

    # Output paths
    comparison_save_path = script_dir / "ci_NMC811_LFP_LFPSolid_comparison.png"

    heatmap_save_path = script_dir / "cumulative_CI_heatmap_NMC811_vs_LFP_vs_LFPSolid.png"

    print("\nUsing files:")
    print(f"  NMC 811:   {nmc_csv_path}")
    print(f"  LFP:       {lfp_csv_path}")
    print(f"  LFP Solid: {lfp_solid_csv_path}")
    print(f"  CI plot:   {comparison_save_path}")
    print(f"  Heatmap:   {heatmap_save_path}")

    # ========================================================
    # 1. COMPARISON BAR PLOT
    # ========================================================

    fig, ax, nmc_stats, lfp_stats, lfp_solid_stats = plot_ci_three_case_comparison(
        nmc_csv_path=str(nmc_csv_path),
        lfp_csv_path=str(lfp_csv_path),
        lfp_solid_csv_path=str(lfp_solid_csv_path),
        save_path=str(comparison_save_path),
        n_samples=1000,
        uncertainty_pct=0.05,
        dpi=800,
        figsize=(11, 9),
        random_seed=42
    )

    # ========================================================
    # 2. CUMULATIVE CI HEATMAP SENSITIVITY PLOT
    # ========================================================

    fig_hm, ax_hm, heatmap_data = plot_cumulative_ci_heatmap_three_case_comparison(
        nmc_csv_path=str(nmc_csv_path),
        lfp_csv_path=str(lfp_csv_path),
        lfp_solid_csv_path=str(lfp_solid_csv_path),
        save_path=str(heatmap_save_path),
        variation_pct=0.05,
        dpi=800,
        figsize=(11, 9),
        cmap=HEATMAP_CMAP
    )

    print("\n" + "=" * 70)
    print("ALL CI COMPARISON AND HEATMAP SENSITIVITY ANALYSIS COMPLETED")
    print("=" * 70)
    print("\nGenerated files:")
    print(f"  - {comparison_save_path.name}")
    print(f"  - {heatmap_save_path.name}")
    print("=" * 70)