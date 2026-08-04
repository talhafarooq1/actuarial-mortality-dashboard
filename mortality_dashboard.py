"""
Actuarial Mortality & Longevity Analysis Dashboard
===================================================
U.S. Period Life Tables | Historical (2000-2021) & Projected (2030)

This script constructs realistic period life tables from first principles
using the Gompertz-Makeham mortality law, then generates an 8-panel
publication-quality dashboard for actuarial analysis.

Author: [Your Name]
Date: August 2026
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import seaborn as sns
import os

# =============================================================================
# CONFIGURATION
# =============================================================================
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

OUTPUT_DIR = 'outputs'
DATA_DIR = 'data'
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# Color scheme
MALE_COLOR = '#2E86AB'
FEMALE_COLOR = '#A23B72'
COLORS_YEAR = {2000: '#888888', 2010: '#44AF69', 2021: '#2E86AB', 2030: '#F18F01'}

# =============================================================================
# PART 1: BUILD REALISTIC U.S. PERIOD LIFE TABLES
# Calibrated to SSA Period Life Table 2021 & CDC NVSR patterns
# =============================================================================

def build_life_table(sex, year, radix=100000):
    """
    Construct a realistic period life table using the Gompertz-Makeham
    mortality law, calibrated to approximate actual U.S. mortality experience.

    Parameters
    ----------
    sex : str
        'Male' or 'Female'
    year : int
        Calendar year (2000, 2010, 2021, or 2030)
    radix : int
        Initial cohort size (default 100,000)

    Returns
    -------
    pd.DataFrame
        Life table with columns: Age, qx, px, lx, dx, Lx, Tx, ex, mx, mu, Sex, Year
    """
    ages = np.arange(0, 120)

    # Target life expectancy at birth (approximate U.S. values)
    # Sources: SSA Period Life Table 2021, CDC NVSR Vol 72 No 12
    if sex == 'Male':
        e0_targets = {2000: 74.1, 2010: 76.2, 2021: 73.2, 2030: 76.5}
        infant_q = {2000: 0.0069, 2010: 0.0056, 2021: 0.0057, 2030: 0.0048}
        a_param = 0.00035   # Makeham constant
        b_param = 0.00045   # Gompertz b
        c_param = 1.095     # Gompertz c
    else:  # Female
        e0_targets = {2000: 79.3, 2010: 81.1, 2021: 79.1, 2030: 81.2}
        infant_q = {2000: 0.0056, 2010: 0.0047, 2021: 0.0050, 2030: 0.0042}
        a_param = 0.00030
        b_param = 0.00030
        c_param = 1.098

    e0_target = e0_targets.get(year, 76.0)
    q0 = infant_q.get(year, 0.0055)

    # -------------------------------------------------------------------------
    # Step 1: Build force of mortality mu(x)
    # -------------------------------------------------------------------------
    mu = np.zeros(120)

    # Age 0: infant mortality
    mu[0] = -np.log(1 - min(q0, 0.999))

    # Ages 1-4: declining child mortality
    for a in range(1, 5):
        mu[a] = mu[0] * (0.28 - 0.045 * a)

    # Ages 5-14: minimum mortality plateau
    for a in range(5, 15):
        mu[a] = 0.00012 + 0.000006 * (a - 5)

    # Ages 15-24: accident hump (teen/young adult risk peak)
    for a in range(15, 25):
        hump = 0.0008 * np.exp(-0.5 * ((a - 21) / 2.5) ** 2)
        mu[a] = 0.00018 + hump

    # Ages 25+: Gompertz-Makeham exponential increase
    for a in range(25, 120):
        mu[a] = a_param + b_param * (c_param ** (a - 25))

    mu = np.maximum(mu, 1e-10)

    # -------------------------------------------------------------------------
    # Step 2: Calibrate adult mortality scale to hit target e0
    # -------------------------------------------------------------------------
    best_scale = 1.0
    best_diff = 999

    for scale in np.linspace(0.5, 2.0, 151):
        mu_s = mu.copy()
        mu_s[25:] *= scale

        qx_test = np.clip(1 - np.exp(-mu_s), 0, 1.0)

        lx_test = np.zeros(120)
        lx_test[0] = radix
        for a in range(119):
            lx_test[a+1] = lx_test[a] * (1 - qx_test[a])

        Lx_test = np.zeros(120)
        for a in range(119):
            if a == 0:
                Lx_test[a] = 0.3 * lx_test[a] + 0.7 * lx_test[a+1]
            else:
                Lx_test[a] = 0.5 * (lx_test[a] + lx_test[a+1])
        Lx_test[119] = lx_test[119] / mu_s[119]

        Tx_test = np.zeros(120)
        Tx_test[119] = Lx_test[119]
        for a in range(118, -1, -1):
            Tx_test[a] = Tx_test[a+1] + Lx_test[a]

        diff = abs(Tx_test[0] / lx_test[0] - e0_target)
        if diff < best_diff:
            best_diff = diff
            best_scale = scale

    # Apply best scale
    mu[25:] *= best_scale
    mu = np.maximum(mu, 1e-10)

    # -------------------------------------------------------------------------
    # Step 3: Convert to life table functions
    # -------------------------------------------------------------------------
    qx = np.clip(1 - np.exp(-mu), 0, 1.0)
    px = 1 - qx

    lx = np.zeros(120)
    lx[0] = radix
    dx = np.zeros(120)

    for a in range(120):
        dx[a] = lx[a] * qx[a]
        if a < 119:
            lx[a+1] = lx[a] - dx[a]

    Lx = np.zeros(120)
    for a in range(119):
        if a == 0:
            Lx[a] = 0.3 * lx[a] + 0.7 * lx[a+1]
        else:
            Lx[a] = 0.5 * (lx[a] + lx[a+1])
    Lx[119] = lx[119] / mu[119]

    Tx = np.zeros(120)
    Tx[119] = Lx[119]
    for a in range(118, -1, -1):
        Tx[a] = Tx[a+1] + Lx[a]

    ex = Tx / np.maximum(lx, 1)
    mx = dx / np.maximum(Lx, 1)

    return pd.DataFrame({
        'Age': ages,
        'qx': qx,
        'px': px,
        'lx': lx,
        'dx': dx,
        'Lx': Lx,
        'Tx': Tx,
        'ex': ex,
        'mx': mx,
        'mu': mu,
        'Sex': sex,
        'Year': year
    })


def build_all_tables(years, sexes):
    """Build life tables for all year/sex combinations."""
    tables = []
    for year in years:
        for sex in sexes:
            tables.append(build_life_table(sex, year))
    return pd.concat(tables, ignore_index=True)


# =============================================================================
# PART 2: BUILD THE 8-PANEL DASHBOARD
# =============================================================================

def create_dashboard(mortality_df):
    """Generate the full 8-panel actuarial dashboard."""

    fig = plt.figure(figsize=(22, 28))
    gs = gridspec.GridSpec(4, 2, figure=fig, hspace=0.35, wspace=0.25,
                           height_ratios=[1, 1, 1, 1.2])

    years = sorted(mortality_df['Year'].unique())
    subset_2021 = mortality_df[mortality_df['Year'] == 2021]

    # -------------------------------------------------------------------------
    # PANEL 1: Survival Curves (l_x)
    # -------------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    for year in years:
        for sex, _ in [('Male', MALE_COLOR), ('Female', FEMALE_COLOR)]:
            sub = mortality_df[(mortality_df['Year']==year) & (mortality_df['Sex']==sex)]
            alpha = 0.9 if year == 2021 else 0.5
            lw = 2.5 if year == 2021 else 1.5
            ls = '-' if sex == 'Male' else '--'
            ax1.plot(sub['Age'], sub['lx']/1000,
                    color=COLORS_YEAR[year], linestyle=ls, linewidth=lw, alpha=alpha,
                    label=f"{sex} {year}")

    ax1.set_xlabel('Age', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Survivors (thousands)', fontsize=12, fontweight='bold')
    ax1.set_title('PANEL 1: Survival Curves by Sex & Year\n(Period Life Table: lₓ)',
                  fontsize=14, fontweight='bold', pad=15)
    ax1.legend(loc='upper right', fontsize=9, ncol=2, framealpha=0.9)
    ax1.set_xlim(0, 110)
    ax1.set_ylim(0, 105)
    ax1.axhline(y=50, color='red', linestyle=':', alpha=0.4)
    ax1.text(108, 51, '50% survival', fontsize=9, color='red', alpha=0.6, ha='right')
    ax1.grid(True, alpha=0.3)

    # -------------------------------------------------------------------------
    # PANEL 2: Mortality Rates (q_x) - Log scale
    # -------------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    for year in years:
        for sex, _ in [('Male', MALE_COLOR), ('Female', FEMALE_COLOR)]:
            sub = mortality_df[(mortality_df['Year']==year) & (mortality_df['Sex']==sex)]
            alpha = 0.9 if year == 2021 else 0.5
            lw = 2.5 if year == 2021 else 1.5
            ls = '-' if sex == 'Male' else '--'
            ax2.semilogy(sub['Age'], sub['qx'],
                        color=COLORS_YEAR[year], linestyle=ls, linewidth=lw, alpha=alpha)

    ax2.set_xlabel('Age', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Probability of Death qₓ (log scale)', fontsize=12, fontweight='bold')
    ax2.set_title('PANEL 2: Age-Specific Mortality Rates\n(Gompertz Exponential After Age 30)',
                  fontsize=14, fontweight='bold', pad=15)
    ax2.set_xlim(0, 110)
    ax2.set_ylim(1e-5, 1)
    ax2.axvline(x=65, color='green', linestyle=':', alpha=0.5)
    ax2.text(65.5, 0.3, 'Retirement Age\n(65)', fontsize=9, color='green', alpha=0.7)
    ax2.grid(True, alpha=0.3, which='both')

    legend_elements = [
        Line2D([0], [0], color=MALE_COLOR, lw=2, label='Male'),
        Line2D([0], [0], color=FEMALE_COLOR, lw=2, linestyle='--', label='Female'),
        Line2D([0], [0], color=COLORS_YEAR[2000], lw=2, label='2000'),
        Line2D([0], [0], color=COLORS_YEAR[2010], lw=2, label='2010'),
        Line2D([0], [0], color=COLORS_YEAR[2021], lw=3, label='2021'),
        Line2D([0], [0], color=COLORS_YEAR[2030], lw=2, label='2030 (Proj)')
    ]
    ax2.legend(handles=legend_elements, loc='lower right', fontsize=9, ncol=2, framealpha=0.9)

    # -------------------------------------------------------------------------
    # PANEL 3: Life Expectancy at Birth Trend
    # -------------------------------------------------------------------------
    ax3 = fig.add_subplot(gs[1, 0])
    le_birth = mortality_df[mortality_df['Age']==0].groupby(['Year','Sex'])['ex'].first().unstack()
    ax3.plot(le_birth.index, le_birth['Male'], marker='o', markersize=10,
             linewidth=3, color=MALE_COLOR, label='Male')
    ax3.plot(le_birth.index, le_birth['Female'], marker='s', markersize=10,
             linewidth=3, color=FEMALE_COLOR, linestyle='--', label='Female')
    ax3.fill_between(le_birth.index, le_birth['Male'], le_birth['Female'],
                     alpha=0.15, color='purple')

    for year in le_birth.index:
        ax3.annotate(f"{le_birth.loc[year,'Male']:.1f}",
                    xy=(year, le_birth.loc[year,'Male']),
                    xytext=(0, 12), textcoords='offset points',
                    ha='center', fontsize=9, color=MALE_COLOR, fontweight='bold')
        ax3.annotate(f"{le_birth.loc[year,'Female']:.1f}",
                    xy=(year, le_birth.loc[year,'Female']),
                    xytext=(0, -18), textcoords='offset points',
                    ha='center', fontsize=9, color=FEMALE_COLOR, fontweight='bold')

    ax3.set_xlabel('Year', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Life Expectancy at Birth (years)', fontsize=12, fontweight='bold')
    ax3.set_title('PANEL 3: Life Expectancy at Birth Trend\n(Gender Gap & COVID-19 Impact)',
                  fontsize=14, fontweight='bold', pad=15)
    ax3.legend(loc='upper left', fontsize=10)
    ax3.set_ylim(70, 85)
    ax3.grid(True, alpha=0.3)
    ax3.axvline(x=2021, color='red', linestyle=':', alpha=0.5)
    ax3.text(2021.1, 71.5, 'COVID-19\nDip', fontsize=9, color='red', alpha=0.7)

    # -------------------------------------------------------------------------
    # PANEL 4: Remaining Life Expectancy by Current Age (2021)
    # -------------------------------------------------------------------------
    ax4 = fig.add_subplot(gs[1, 1])
    for sex, color in [('Male', MALE_COLOR), ('Female', FEMALE_COLOR)]:
        data = subset_2021[subset_2021['Sex']==sex]
        ax4.plot(data['Age'], data['ex'], linewidth=2.5, color=color, label=sex)
        for mark_age in [0, 25, 45, 65, 85]:
            row = data[data['Age']==mark_age]
            if len(row) > 0:
                ax4.scatter(mark_age, row['ex'].values[0], s=80, color=color, zorder=5)
                ax4.annotate(f"e{mark_age}={row['ex'].values[0]:.1f}",
                            xy=(mark_age, row['ex'].values[0]),
                            xytext=(5, 8), textcoords='offset points', fontsize=8)

    ax4.set_xlabel('Current Age', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Remaining Life Expectancy (years)', fontsize=12, fontweight='bold')
    ax4.set_title('PANEL 4: Remaining Life Expectancy by Age (2021)\n(Period eₓ: Expected Future Lifetime)',
                  fontsize=14, fontweight='bold', pad=15)
    ax4.legend(loc='upper right', fontsize=10)
    ax4.set_xlim(0, 105)
    ax4.set_ylim(0, 80)
    ax4.axvline(x=65, color='green', linestyle=':', alpha=0.5)
    ax4.grid(True, alpha=0.3)

    # -------------------------------------------------------------------------
    # PANEL 5: Death Distribution (d_x) - Modal Age at Death
    # -------------------------------------------------------------------------
    ax5 = fig.add_subplot(gs[2, 0])
    for sex, color in [('Male', MALE_COLOR), ('Female', FEMALE_COLOR)]:
        data = subset_2021[subset_2021['Sex']==sex]
        ax5.fill_between(data['Age'], data['dx']/1000, alpha=0.3, color=color)
        ax5.plot(data['Age'], data['dx']/1000, linewidth=2.5, color=color, label=sex)
        modal_age = data.loc[data['dx'].idxmax(), 'Age']
        modal_dx = data['dx'].max() / 1000
        ax5.axvline(x=modal_age, color=color, linestyle=':', alpha=0.7)
        ax5.text(modal_age+1, modal_dx*0.9, f'Modal: {modal_age}',
                fontsize=9, color=color, fontweight='bold')

    ax5.set_xlabel('Age at Death', fontsize=12, fontweight='bold')
    ax5.set_ylabel('Deaths (thousands)', fontsize=12, fontweight='bold')
    ax5.set_title('PANEL 5: Distribution of Deaths by Age (2021)\n(Modal Age at Death)',
                  fontsize=14, fontweight='bold', pad=15)
    ax5.legend(loc='upper left', fontsize=10)
    ax5.set_xlim(0, 110)
    ax5.grid(True, alpha=0.3)

    # -------------------------------------------------------------------------
    # PANEL 6: Heatmap - Mortality Rate by Age and Year
    # -------------------------------------------------------------------------
    ax6 = fig.add_subplot(gs[2, 1])
    male_pivot = mortality_df[mortality_df['Sex']=='Male'].pivot(index='Age', columns='Year', values='qx')
    male_pivot_subset = male_pivot.loc[0:100, :]
    im = ax6.imshow(np.log10(male_pivot_subset.values), aspect='auto', cmap='YlOrRd',
                    extent=[1997.5, 2032.5, 100.5, -0.5])
    ax6.set_xlabel('Year', fontsize=12, fontweight='bold')
    ax6.set_ylabel('Age', fontsize=12, fontweight='bold')
    ax6.set_title('PANEL 6: Male Mortality Rate Heatmap\n(log₁₀ qₓ by Age and Year)',
                  fontsize=14, fontweight='bold', pad=15)
    cbar = plt.colorbar(im, ax=ax6, fraction=0.046, pad=0.04)
    cbar.set_label('log₁₀(qₓ)', rotation=270, labelpad=20, fontsize=11)
    ax6.set_yticks([0, 25, 50, 65, 85, 100])
    ax6.set_xticks([2000, 2010, 2021, 2030])

    # -------------------------------------------------------------------------
    # PANEL 7: Probability of Surviving to Key Ages
    # -------------------------------------------------------------------------
    ax7 = fig.add_subplot(gs[3, 0])
    key_ages = [25, 45, 65, 85, 100]
    survival_probs = {}
    for sex in ['Male', 'Female']:
        survival_probs[sex] = []
        data = subset_2021[subset_2021['Sex']==sex]
        l0 = data[data['Age']==0]['lx'].values[0]
        for ka in key_ages:
            lk = data[data['Age']==ka]['lx'].values[0]
            survival_probs[sex].append(lk / l0 * 100)

    x = np.arange(len(key_ages))
    width = 0.35
    bars1 = ax7.bar(x - width/2, survival_probs['Male'], width, label='Male',
                    color=MALE_COLOR, alpha=0.85, edgecolor='white')
    bars2 = ax7.bar(x + width/2, survival_probs['Female'], width, label='Female',
                    color=FEMALE_COLOR, alpha=0.85, edgecolor='white')

    for bar in bars1:
        height = bar.get_height()
        ax7.annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom',
                    fontsize=9, fontweight='bold', color=MALE_COLOR)
    for bar in bars2:
        height = bar.get_height()
        ax7.annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom',
                    fontsize=9, fontweight='bold', color=FEMALE_COLOR)

    ax7.set_ylabel('Probability of Survival (%)', fontsize=12, fontweight='bold')
    ax7.set_title('PANEL 7: Probability of Surviving to Key Ages (2021)\n(From Birth: ₁p₀)',
                  fontsize=14, fontweight='bold', pad=15)
    ax7.set_xticks(x)
    ax7.set_xticklabels([f'Age {a}' for a in key_ages])
    ax7.legend(fontsize=10)
    ax7.set_ylim(0, 105)
    ax7.grid(True, alpha=0.3, axis='y')

    # -------------------------------------------------------------------------
    # PANEL 8: Force of Mortality & Gompertz Visualization
    # -------------------------------------------------------------------------
    ax8 = fig.add_subplot(gs[3, 1])
    for sex, color in [('Male', MALE_COLOR), ('Female', FEMALE_COLOR)]:
        data = subset_2021[subset_2021['Sex']==sex]
        ages_adult = data[data['Age'] >= 25]['Age']
        mu_adult = data[data['Age'] >= 25]['mu']
        ax8.semilogy(ages_adult, mu_adult, linewidth=2.5, color=color, label=f'{sex} (Actual)')

        # Fit Gompertz line for ages 30-90
        fit_ages = data[(data['Age'] >= 30) & (data['Age'] <= 90)]['Age'].values
        fit_mu = data[(data['Age'] >= 30) & (data['Age'] <= 90)]['mu'].values
        log_mu = np.log(fit_mu)
        coeffs = np.polyfit(fit_ages, log_mu, 1)
        fit_line = np.exp(coeffs[1]) * np.exp(coeffs[0] * fit_ages)
        ax8.semilogy(fit_ages, fit_line, '--', linewidth=1.5, color=color, alpha=0.7,
                    label=f'{sex} Gompertz Fit')

    ax8.set_xlabel('Age', fontsize=12, fontweight='bold')
    ax8.set_ylabel('Force of Mortality μₓ (log scale)', fontsize=12, fontweight='bold')
    ax8.set_title('PANEL 8: Force of Mortality & Gompertz Law (2021)\n(μₓ ≈ a · e^(b·x) for Ages 30+)',
                  fontsize=14, fontweight='bold', pad=15)
    ax8.legend(loc='lower right', fontsize=9)
    ax8.set_xlim(20, 110)
    ax8.set_ylim(1e-4, 2)
    ax8.grid(True, alpha=0.3, which='both')
    ax8.axvline(x=65, color='green', linestyle=':', alpha=0.5)

    # Main title
    fig.suptitle('ACTUARIAL MORTALITY & LONGEVITY ANALYSIS DASHBOARD\n'
                 'U.S. Period Life Tables | Historical (2000-2021) & Projected (2030)',
                 fontsize=20, fontweight='bold', y=0.98)

    # Footer
    fig.text(0.5, 0.01,
             'Data: Synthetic dataset calibrated to SSA Period Life Table 2021 & CDC NVSR patterns | '
             'Methods: Gompertz-Makeham mortality law, standard life table functions (lₓ, dₓ, Lₓ, Tₓ, eₓ)',
             ha='center', fontsize=10, style='italic', color='gray')

    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    return fig


def create_standalone_charts(mortality_df):
    """Generate individual high-resolution charts for LinkedIn/portfolio use."""

    years = sorted(mortality_df['Year'].unique())
    subset_2021 = mortality_df[mortality_df['Year'] == 2021]

    # --- Chart A: Survival Curves ---
    fig, ax = plt.subplots(figsize=(12, 7))
    for year in years:
        for sex, _ in [('Male', MALE_COLOR), ('Female', FEMALE_COLOR)]:
            sub = mortality_df[(mortality_df['Year']==year) & (mortality_df['Sex']==sex)]
            alpha = 0.95 if year == 2021 else 0.55
            lw = 3.0 if year == 2021 else 1.8
            ls = '-' if sex == 'Male' else '--'
            marker = '' if year != 2021 else ('o' if sex == 'Male' else 's')
            markevery = 10 if year == 2021 else None
            ax.plot(sub['Age'], sub['lx']/1000,
                    color=COLORS_YEAR[year], linestyle=ls, linewidth=lw, alpha=alpha,
                    marker=marker, markevery=markevery, markersize=5,
                    label=f"{sex} {year}")

    ax.set_xlabel('Age', fontsize=14, fontweight='bold')
    ax.set_ylabel('Survivors (thousands)', fontsize=14, fontweight='bold')
    ax.set_title('U.S. Period Life Table Survival Curves (lₓ)\nHistorical & Projected Mortality by Sex',
                 fontsize=16, fontweight='bold', pad=20)
    ax.legend(loc='upper right', fontsize=11, ncol=2, framealpha=0.95, edgecolor='gray')
    ax.set_xlim(0, 110); ax.set_ylim(0, 105)
    ax.axhline(y=50, color='red', linestyle=':', alpha=0.5, linewidth=1.5)
    ax.text(108, 51, '50% survival', fontsize=11, color='red', alpha=0.6, ha='right', fontstyle='italic')
    ax.grid(True, alpha=0.3)
    ax.set_facecolor('#fafafa')
    fig.patch.set_facecolor('white')
    plt.tight_layout()
    fig.savefig(f'{OUTPUT_DIR}/01_survival_curves.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)

    # --- Chart B: Life Expectancy Trend ---
    fig, ax = plt.subplots(figsize=(12, 7))
    le_birth = mortality_df[mortality_df['Age']==0].groupby(['Year','Sex'])['ex'].first().unstack()
    ax.plot(le_birth.index, le_birth['Male'], marker='o', markersize=12,
            linewidth=3.5, color=MALE_COLOR, label='Male', markeredgecolor='white', markeredgewidth=2)
    ax.plot(le_birth.index, le_birth['Female'], marker='s', markersize=12,
            linewidth=3.5, color=FEMALE_COLOR, linestyle='--', label='Female',
            markeredgecolor='white', markeredgewidth=2)
    ax.fill_between(le_birth.index, le_birth['Male'], le_birth['Female'],
                    alpha=0.12, color='purple')

    for year in le_birth.index:
        ax.annotate(f"{le_birth.loc[year,'Male']:.1f}",
                    xy=(year, le_birth.loc[year,'Male']),
                    xytext=(0, 16), textcoords='offset points',
                    ha='center', fontsize=11, color=MALE_COLOR, fontweight='bold')
        ax.annotate(f"{le_birth.loc[year,'Female']:.1f}",
                    xy=(year, le_birth.loc[year,'Female']),
                    xytext=(0, -22), textcoords='offset points',
                    ha='center', fontsize=11, color=FEMALE_COLOR, fontweight='bold')

    ax.set_xlabel('Year', fontsize=14, fontweight='bold')
    ax.set_ylabel('Life Expectancy at Birth (years)', fontsize=14, fontweight='bold')
    ax.set_title('U.S. Life Expectancy at Birth: Trend & Gender Gap\n(Period Life Tables 2000-2030)',
                 fontsize=16, fontweight='bold', pad=20)
    ax.legend(loc='upper left', fontsize=12, framealpha=0.95, edgecolor='gray')
    ax.set_ylim(70, 85)
    ax.grid(True, alpha=0.3)
    ax.axvline(x=2021, color='red', linestyle=':', alpha=0.6, linewidth=2)
    ax.text(2021.2, 71.2, 'COVID-19\nImpact', fontsize=11, color='red', alpha=0.8, fontweight='bold')
    ax.set_facecolor('#fafafa')
    fig.patch.set_facecolor('white')
    plt.tight_layout()
    fig.savefig(f'{OUTPUT_DIR}/02_life_expectancy_trend.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)

    # --- Chart C: Mortality Rate by Age (log scale) ---
    fig, ax = plt.subplots(figsize=(12, 7))
    for year in years:
        for sex, _ in [('Male', MALE_COLOR), ('Female', FEMALE_COLOR)]:
            sub = mortality_df[(mortality_df['Year']==year) & (mortality_df['Sex']==sex)]
            alpha = 0.95 if year == 2021 else 0.55
            lw = 3.0 if year == 2021 else 1.8
            ls = '-' if sex == 'Male' else '--'
            ax.semilogy(sub['Age'], sub['qx'],
                       color=COLORS_YEAR[year], linestyle=ls, linewidth=lw, alpha=alpha)

    ax.set_xlabel('Age', fontsize=14, fontweight='bold')
    ax.set_ylabel('Probability of Death qₓ (log scale)', fontsize=14, fontweight='bold')
    ax.set_title('Age-Specific Mortality Rates & Gompertz Law\n(Exponential Increase After Age 30)',
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xlim(0, 110)
    ax.set_ylim(1e-5, 1)
    ax.axvline(x=65, color='green', linestyle=':', alpha=0.6, linewidth=2)
    ax.text(65.5, 0.2, 'Retirement\nAge (65)', fontsize=11, color='green', alpha=0.8, fontweight='bold')
    ax.grid(True, alpha=0.3, which='both')

    legend_elements = [
        Line2D([0], [0], color=MALE_COLOR, lw=3, label='Male'),
        Line2D([0], [0], color=FEMALE_COLOR, lw=3, linestyle='--', label='Female'),
        Line2D([0], [0], color=COLORS_YEAR[2000], lw=2.5, label='2000'),
        Line2D([0], [0], color=COLORS_YEAR[2010], lw=2.5, label='2010'),
        Line2D([0], [0], color=COLORS_YEAR[2021], lw=3.5, label='2021'),
        Line2D([0], [0], color=COLORS_YEAR[2030], lw=2.5, label='2030 (Proj)')
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=11, ncol=2,
              framealpha=0.95, edgecolor='gray')
    ax.set_facecolor('#fafafa')
    fig.patch.set_facecolor('white')
    plt.tight_layout()
    fig.savefig(f'{OUTPUT_DIR}/03_mortality_rates_gompertz.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)

    # --- Chart D: Death Distribution & Survival Probabilities ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    for sex, color in [('Male', MALE_COLOR), ('Female', FEMALE_COLOR)]:
        data = subset_2021[subset_2021['Sex']==sex]
        ax1.fill_between(data['Age'], data['dx']/1000, alpha=0.25, color=color)
        ax1.plot(data['Age'], data['dx']/1000, linewidth=2.5, color=color, label=sex)
        modal_age = data.loc[data['dx'].idxmax(), 'Age']
        modal_dx = data['dx'].max() / 1000
        ax1.axvline(x=modal_age, color=color, linestyle=':', alpha=0.7, linewidth=1.5)
        ax1.text(modal_age+1.5, modal_dx*0.92, f'{sex} Modal: {modal_age}',
                fontsize=11, color=color, fontweight='bold')

    ax1.set_xlabel('Age at Death', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Deaths (thousands)', fontsize=13, fontweight='bold')
    ax1.set_title('Distribution of Deaths by Age (2021)', fontsize=15, fontweight='bold', pad=15)
    ax1.legend(loc='upper left', fontsize=11)
    ax1.set_xlim(0, 110)
    ax1.grid(True, alpha=0.3)
    ax1.set_facecolor('#fafafa')

    key_ages = [25, 45, 65, 85, 100]
    survival_probs = {}
    for sex in ['Male', 'Female']:
        survival_probs[sex] = []
        data = subset_2021[subset_2021['Sex']==sex]
        l0 = data[data['Age']==0]['lx'].values[0]
        for ka in key_ages:
            lk = data[data['Age']==ka]['lx'].values[0]
            survival_probs[sex].append(lk / l0 * 100)

    x = np.arange(len(key_ages))
    width = 0.35
    bars1 = ax2.bar(x - width/2, survival_probs['Male'], width, label='Male',
                    color=MALE_COLOR, alpha=0.85, edgecolor='white', linewidth=1.5)
    bars2 = ax2.bar(x + width/2, survival_probs['Female'], width, label='Female',
                    color=FEMALE_COLOR, alpha=0.85, edgecolor='white', linewidth=1.5)

    for bar in bars1:
        height = bar.get_height()
        ax2.annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 4), textcoords="offset points", ha='center', va='bottom',
                    fontsize=10, fontweight='bold', color=MALE_COLOR)
    for bar in bars2:
        height = bar.get_height()
        ax2.annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 4), textcoords="offset points", ha='center', va='bottom',
                    fontsize=10, fontweight='bold', color=FEMALE_COLOR)

    ax2.set_ylabel('Probability of Survival (%)', fontsize=13, fontweight='bold')
    ax2.set_title('Probability of Surviving to Key Ages (2021)', fontsize=15, fontweight='bold', pad=15)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f'Age {a}' for a in key_ages])
    ax2.legend(fontsize=11)
    ax2.set_ylim(0, 105)
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.set_facecolor('#fafafa')

    fig.suptitle('Actuarial Mortality Analysis: Death Distribution & Survival Probabilities',
                 fontsize=17, fontweight='bold', y=1.02)
    fig.patch.set_facecolor('white')
    plt.tight_layout()
    fig.savefig(f'{OUTPUT_DIR}/04_death_distribution_survival.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)


def export_data(mortality_df):
    """Export life table data and summary statistics to CSV."""
    mortality_df.to_csv(f'{DATA_DIR}/us_life_tables_2000_2030.csv', index=False)

    summary = []
    for year in sorted(mortality_df['Year'].unique()):
        for sex in ['Male', 'Female']:
            data = mortality_df[(mortality_df['Year']==year) & (mortality_df['Sex']==sex)]
            e0 = data[data['Age']==0]['ex'].values[0]
            e65 = data[data['Age']==65]['ex'].values[0]
            l65 = data[data['Age']==65]['lx'].values[0]
            q0 = data[data['Age']==0]['qx'].values[0]
            q65 = data[data['Age']==65]['qx'].values[0]
            modal_age = data.loc[data['dx'].idxmax(), 'Age']
            summary.append({
                'Year': year, 'Sex': sex, 'e0': round(e0,2), 'e65': round(e65,2),
                'l65': round(l65,0), 'q0': round(q0,5), 'q65': round(q65,5),
                'Modal_Age_Death': int(modal_age)
            })

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(f'{DATA_DIR}/life_table_summary_stats.csv', index=False)
    return summary_df


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("ACTUARIAL MORTALITY & LONGEVITY DASHBOARD")
    print("=" * 60)

    # Build life tables
    print("\n[1/4] Building period life tables...")
    years = [2000, 2010, 2021, 2030]
    sexes = ['Male', 'Female']
    mortality_df = build_all_tables(years, sexes)
    print(f"      Generated {mortality_df.shape[0]} rows across {len(years)} years x {len(sexes)} sexes")

    # Quality check
    print("\n[2/4] Quality check:")
    for sex in sexes:
        for year in [2021]:
            subset = mortality_df[(mortality_df['Year']==year) & (mortality_df['Sex']==sex)]
            e0 = subset[subset['Age']==0]['ex'].values[0]
            print(f"      {sex} {year}: e0 = {e0:.2f} years")

    # Export data
    print("\n[3/4] Exporting data to CSV...")
    summary_df = export_data(mortality_df)
    print(f"      Saved: us_life_tables_2000_2030.csv")
    print(f"      Saved: life_table_summary_stats.csv")

    # Generate charts
    print("\n[4/4] Generating visualizations...")
    print("      Creating 8-panel dashboard...")
    fig = create_dashboard(mortality_df)
    fig.savefig(f'{OUTPUT_DIR}/actuarial_mortality_dashboard.png', dpi=200,
                bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f"      Saved: actuarial_mortality_dashboard.png")

    print("      Creating standalone charts...")
    create_standalone_charts(mortality_df)
    print(f"      Saved: 01_survival_curves.png")
    print(f"      Saved: 02_life_expectancy_trend.png")
    print(f"      Saved: 03_mortality_rates_gompertz.png")
    print(f"      Saved: 04_death_distribution_survival.png")

    print("\n" + "=" * 60)
    print("DONE. All outputs saved to 'outputs/' and 'data/' folders.")
    print("=" * 60)
