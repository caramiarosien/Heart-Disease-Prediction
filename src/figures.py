"""Figure code for the external validation study (moved out of 03_evaluate_external.py).

Draws the three 300 DPI figures from the tables that 01, 02 and 03 write:
- `results/figures/fig1_cohort_audit.png`
- `results/figures/fig2_external_performance.png`
- `results/figures/fig3_shift_diagnostics.png`

This file only draws. It computes no new numbers for the report; every value
shown comes from a table in `results/tables/`.
"""

from __future__ import annotations

import matplotlib

# Use non-interactive backend for reproducible headless rendering on macOS/Linux
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from common import EXCLUDED_PORTABILITY_FEATURES, FIGURES_DIR, TABLES_DIR


# Colorblind-safe Okabe-Ito palette
OKABE_ITO = {
    "blue": "#0072B2",
    "teal": "#009E73",
    "vermilion": "#D55E00",
    "amber": "#E69F00",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "charcoal": "#222222",
    "gray": "#666666",
    "light_gray": "#E6E6E6",
}

# Neutral bar colour for hospitals in Figure 1B (not one of the model colours)
HOSPITAL_BAR_COLOR = "#BDBDBD"

MODEL_STYLES: dict[str, dict[str, str | float]] = {
    "Full-13 + LogReg": {
        "color": OKABE_ITO["blue"],
        "marker": "o",
        "short": "Full-13 LogReg",
    },
    "Core-10 + LogReg": {
        "color": OKABE_ITO["teal"],
        "marker": "s",
        "short": "Core-10 LogReg",
    },
    "Full-13 + RF": {
        "color": OKABE_ITO["vermilion"],
        "marker": "^",
        "short": "Full-13 RF",
    },
    "Core-10 + RF": {
        "color": OKABE_ITO["amber"],
        "marker": "D",
        "short": "Core-10 RF",
    },
}


def configure_matplotlib_style() -> None:
    """Apply clean, publication-grade typography and axis defaults."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10.5,
            "axes.titlesize": 11.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 11.0,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.9,
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "text.color": "#222222",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def make_fig1_cohort_audit() -> None:
    """Figure 1: Missingness heatmap across hospitals + disease prevalence bar chart."""
    miss_df = pd.read_csv(TABLES_DIR / "missingness_by_hospital.csv")
    cohort_df = pd.read_csv(TABLES_DIR / "cohort_summary.csv")

    # Order rows: Core-10 features on top, Full-13 only (`ca`, `thal`, `slope`) at bottom
    core_rows = miss_df[miss_df["Feature Set"] == "Core-10"].copy()
    full_only_rows = miss_df[miss_df["Feature Set"] == "Full-13 only"].copy()
    core_rows = core_rows.sort_values(
        ["External Pooled (%)", "Feature"], ascending=[False, True]
    )
    full_only_rows = full_only_rows.sort_values(
        ["External Pooled (%)", "Feature"], ascending=[False, True]
    )
    ordered_miss = pd.concat([core_rows, full_only_rows], ignore_index=True)

    hosp_cols = [
        "Cleveland (%)",
        "Hungary (%)",
        "Switzerland (%)",
        "Long Beach VA (%)",
    ]
    hosp_xticklabels = [
        "Cleveland\n(n=303)\n[Train]",
        "Hungary\n(n=294)\n[Ext.]",
        "Switzerland\n(n=123)\n[Ext.]",
        "Long Beach VA\n(n=200)\n[Ext.]",
    ]
    heat_data = ordered_miss[hosp_cols].to_numpy(dtype=float)
    feature_labels = ordered_miss["Feature"].tolist()
    n_core = len(core_rows)

    # Sequential colorblind-safe white -> sky -> Okabe-Ito blue -> deep navy
    cmap = LinearSegmentedColormap.from_list(
        "okabe_missing",
        ["#F8FAFC", "#D6EAF8", "#56B4E9", "#0072B2", "#003B66"],
    )

    fig, (ax_heat, ax_bar) = plt.subplots(
        1,
        2,
        figsize=(15.0, 6.8),
        gridspec_kw={"width_ratios": [1.18, 1.05], "wspace": 0.34},
    )

    # --- Panel A: Missingness Heatmap ---
    im = ax_heat.imshow(heat_data, cmap=cmap, vmin=0.0, vmax=100.0, aspect="auto")

    # Annotate exact percentages with contrast-aware text color
    for r in range(heat_data.shape[0]):
        for c in range(heat_data.shape[1]):
            val = heat_data[r, c]
            txt_color = "white" if val >= 50.0 else "#1A1A1A"
            weight = "bold" if (r >= n_core and c > 0) or val >= 50.0 else "normal"
            ax_heat.text(
                c,
                r,
                f"{val:.1f}%",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=9.2,
                fontweight=weight,
            )

    ax_heat.set_xticks(np.arange(len(hosp_cols)))
    ax_heat.set_xticklabels(hosp_xticklabels, fontsize=9.6)
    ax_heat.set_yticks(np.arange(len(feature_labels)))
    ax_heat.set_yticklabels(feature_labels, fontsize=10.0)
    ax_heat.set_xticks(np.arange(-0.5, len(hosp_cols), 1), minor=True)
    ax_heat.set_yticks(np.arange(-0.5, len(feature_labels), 1), minor=True)
    ax_heat.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax_heat.tick_params(which="minor", bottom=False, left=False)

    # Highlight Full-13-only y-tick labels in Okabe-Ito vermilion and bold
    for idx, tick_label in enumerate(ax_heat.get_yticklabels()):
        if idx >= n_core:
            tick_label.set_color(OKABE_ITO["vermilion"])
            tick_label.set_fontweight("bold")

    # Bold divider separating Core-10 (top 10) from Full-13 only (bottom 3)
    ax_heat.axhline(
        n_core - 0.5, color=OKABE_ITO["vermilion"], linewidth=2.4, linestyle="-"
    )

    # Group labels cleanly placed in the left margin
    ax_heat.text(
        -0.25,
        (n_core - 1) / 2.0,
        "Core-10\nFeatures",
        transform=ax_heat.get_yaxis_transform(),
        ha="center",
        va="center",
        rotation=90,
        fontsize=9.6,
        fontweight="bold",
        color=OKABE_ITO["blue"],
    )
    ax_heat.text(
        -0.25,
        n_core + 1.0,
        "Full-13\nOnly",
        transform=ax_heat.get_yaxis_transform(),
        ha="center",
        va="center",
        rotation=90,
        fontsize=9.6,
        fontweight="bold",
        color=OKABE_ITO["vermilion"],
    )

    cbar = fig.colorbar(im, ax=ax_heat, fraction=0.042, pad=0.03)
    cbar.set_label("Missing Values (%)", fontsize=10.0)
    cbar.ax.tick_params(labelsize=9.2)

    ax_heat.set_title(
        "A. Feature Missingness by Hospital (Impossible Zeros Cleaned)",
        pad=12,
        loc="left",
    )

    # --- Panel B: Disease Prevalence Bar Chart ---
    hospitals = cohort_df["Hospital"].tolist()
    prevalence = cohort_df["Prevalence (%)"].to_numpy(dtype=float)
    n_counts = cohort_df["N"].to_numpy(dtype=int)
    disease_counts = cohort_df["Disease Count"].to_numpy(dtype=int)
    healthy_counts = cohort_df["Healthy Count"].to_numpy(dtype=int)
    majority_acc = cohort_df["Majority-Class Baseline Accuracy (%)"].to_numpy(dtype=float)

    # One neutral grey for every hospital. The Okabe-Ito colours are kept for
    # the four model series in Figures 2 and 3, so a hospital must not borrow one.
    x_pos = np.arange(len(hospitals))
    bars = ax_bar.bar(
        x_pos,
        prevalence,
        width=0.56,
        color=HOSPITAL_BAR_COLOR,
        edgecolor="#222222",
        linewidth=0.8,
        zorder=3,
    )

    # Reference line at Cleveland training prevalence (first row of cohort_summary)
    clev_prev = float(prevalence[0])
    ax_bar.axhline(
        clev_prev,
        color="#222222",
        linestyle="--",
        linewidth=1.3,
        label=f"Cleveland training prevalence ({clev_prev:.1f}%)",
        zorder=4,
    )

    # The prevalence label hangs just below the top of each bar. With these
    # prevalences the dashed Cleveland line is either above the bar top
    # (Cleveland, Hungary) or far below the label (Switzerland, VA), so the two
    # cannot overlap. Patient counts go into the x-axis labels instead.
    for bar, prev in zip(bars, prevalence):
        cx = bar.get_x() + bar.get_width() / 2.0
        ax_bar.text(
            cx,
            prev - 1.5,
            f"{prev:.1f}%",
            ha="center",
            va="top",
            fontsize=9.0,
            fontweight="bold",
            color="#222222",
            zorder=5,
        )

    # Callout for the hospital with the highest prevalence. The text and the arrow
    # target come from cohort_summary.csv; the text box sits at a fixed place in
    # axes coordinates (below the legend), not at a hand-picked data position.
    top = int(np.argmax(prevalence))
    ax_bar.annotate(
        f"{hospitals[top]}: {prevalence[top]:.1f}% prevalence.\n"
        "Calling every patient 'diseased'\n"
        f"gives {majority_acc[top]:.1f}% accuracy and 0%\n"
        "specificity, so ROC-AUC and\n"
        "balanced accuracy are reported.",
        xy=(x_pos[top] - 0.28, prevalence[top]),
        xycoords="data",
        xytext=(0.03, 0.89),
        textcoords="axes fraction",
        ha="left",
        va="top",
        fontsize=8.3,
        color="#222222",
        bbox=dict(
            boxstyle="round,pad=0.42",
            facecolor="white",
            edgecolor="#888888",
            linewidth=1.0,
        ),
        arrowprops=dict(arrowstyle="->", color="#555555", lw=1.2),
        zorder=6,
    )

    ax_bar.legend(
        loc="upper left",
        bbox_to_anchor=(0.01, 0.99),
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=8.5,
    )

    ax_bar.set_xticks(x_pos)
    roles = ["[Train]"] + ["[Ext.]"] * (len(hospitals) - 1)
    ax_bar.set_xticklabels(
        [
            f"{name}\n{role}\nn={n_tot}\n({n_dis}/{n_hlth})"
            for name, role, n_tot, n_dis, n_hlth in zip(
                hospitals, roles, n_counts, disease_counts, healthy_counts
            )
        ],
        fontsize=9.6,
    )
    ax_bar.set_xlabel("Hospital Cohort (n = patients, disease/healthy)")
    ax_bar.set_ylabel("Angiographic Heart Disease Prevalence (%)")
    ax_bar.set_ylim(0, 108)
    ax_bar.set_xlim(-0.62, 3.62)
    ax_bar.yaxis.grid(True, linestyle=":", color="#CCCCCC", zorder=0)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.set_title("B. Target Prevalence Shift Across Cohorts", pad=12, loc="left")

    fig.suptitle(
        "Cohort Audit: Cross-Hospital Missingness Structure and Disease Prevalence Shift",
        fontsize=13.5,
        fontweight="bold",
        y=1.00,
    )

    out_path = FIGURES_DIR / "fig1_cohort_audit.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_external_performance(metrics_df: pd.DataFrame) -> None:
    """Figure 2: Dot-whisker comparison of ROC-AUC and Balanced Accuracy (95% CI)."""
    cohort_order = [
        ("cleveland_cv", "Cleveland\n(5-fold CV, n=303)"),
        ("hungarian", "Hungary\n(n=294)"),
        ("switzerland", "Switzerland\n(n=123)"),
        ("va", "Long Beach VA\n(n=200)"),
    ]
    model_order = [
        "Full-13 + LogReg",
        "Core-10 + LogReg",
        "Full-13 + RF",
        "Core-10 + RF",
    ]
    offsets = np.array([-0.24, -0.08, 0.08, 0.24])

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14.6, 6.3),
        gridspec_kw={"wspace": 0.20},
    )
    # Reserve crisp vertical separation for suptitle -> shared legend -> panel titles
    fig.subplots_adjust(top=0.79)

    panel_specs = [
        (
            axes[0],
            "roc_auc",
            "A. Discrimination: ROC-AUC (95% Bootstrap CI)",
            "ROC-AUC",
            (0.28, 1.06),
        ),
        (
            axes[1],
            "balanced_accuracy",
            "B. Thresholded Quality: Balanced Accuracy at 0.50 (95% CI)",
            "Balanced Accuracy (Threshold = 0.50)",
            (0.28, 1.06),
        ),
    ]

    x_centers = np.arange(len(cohort_order), dtype=float)

    for ax, metric, title, ylabel, ylim in panel_specs:
        # Subtle shaded background separating Internal CV from External Validation
        ax.axvspan(-0.52, 0.50, color="#F2F6FA", zorder=0)
        ax.axvline(0.50, color="#888888", linestyle=":", linewidth=1.2, zorder=1)

        # Chance reference line at 0.50
        ax.axhline(
            0.50,
            color="#555555",
            linestyle="--",
            linewidth=1.2,
            zorder=1,
        )
        ax.text(
            3.46,
            0.508,
            "Chance (0.50)",
            ha="right",
            va="bottom",
            fontsize=8.6,
            color="#555555",
            fontstyle="italic",
        )

        # Section headers cleanly inside top margin above all CIs
        ax.text(
            0.0,
            1.032,
            "Internal CV",
            ha="center",
            va="top",
            fontsize=9.2,
            fontweight="bold",
            color=OKABE_ITO["blue"],
        )
        ax.text(
            2.0,
            1.032,
            "External Validation (Frozen Cleveland Pipelines)",
            ha="center",
            va="top",
            fontsize=9.2,
            fontweight="bold",
            color="#333333",
        )

        # Plot dodged markers with asymmetric 95% bootstrap error bars
        for m_idx, model_label in enumerate(model_order):
            style = MODEL_STYLES[model_label]
            xs = x_centers + offsets[m_idx]
            ys = []
            err_low = []
            err_high = []

            for cohort_key, _ in cohort_order:
                row = metrics_df[
                    (metrics_df["cohort_key"] == cohort_key)
                    & (metrics_df["model_label"] == model_label)
                ].iloc[0]
                est = float(row[metric])
                lo = float(row[f"{metric}_ci_low"])
                hi = float(row[f"{metric}_ci_high"])
                ys.append(est)
                err_low.append(max(0.0, est - lo))
                err_high.append(max(0.0, hi - est))

            ax.errorbar(
                xs,
                ys,
                yerr=[err_low, err_high],
                fmt=str(style["marker"]),
                color=str(style["color"]),
                markerfacecolor=str(style["color"]),
                markeredgecolor="white",
                markeredgewidth=0.9,
                markersize=7.6,
                elinewidth=1.8,
                capsize=3.5,
                capthick=1.3,
                label=str(style["short"]),
                zorder=4,
            )

        ax.set_xticks(x_centers)
        ax.set_xticklabels([label for _, label in cohort_order], fontsize=9.6)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.set_xlim(-0.52, 3.52)
        ax.yaxis.grid(True, linestyle=":", color="#D0D0D0", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(title, pad=10, loc="left")

    # Note regarding wide Switzerland CIs (8 healthy patients)
    axes[0].text(
        2.0,
        0.31,
        "Note: Wide Switzerland CIs reflect\nonly 8 healthy patients (n=123).",
        ha="center",
        va="bottom",
        fontsize=8.4,
        color="#555555",
        fontstyle="italic",
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="white",
            edgecolor="#CCCCCC",
            alpha=0.92,
        ),
    )

    # Shared top legend positioned cleanly between suptitle and panel titles
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=9.8,
        columnspacing=1.8,
        handletextpad=0.5,
    )

    fig.suptitle(
        "Cross-Hospital Generalization of Frozen Cleveland Models (Full-13 vs. Core-10)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )

    out_path = FIGURES_DIR / "fig2_external_performance.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3_shift_diagnostics(
    metrics_df: pd.DataFrame,
    reliance_df: pd.DataFrame,
) -> None:
    """Figure 3: Feature reliance vs missingness (Panel A) & calibration shift (Panel B)."""
    fig, (ax_rel, ax_cal) = plt.subplots(
        1,
        2,
        figsize=(14.8, 6.4),
        gridspec_kw={"wspace": 0.24},
    )

    # --- Panel A: Reliance on Unavailable Clinical Tests (Full-13 + LogReg) ---
    # Note on the Random Forest, with its values read from the reliance table
    rf_drop = reliance_df.set_index("feature")["rf_perm_roc_auc_drop_mean"]
    rf_note = (
        "Full-13 + RF, same for thal and ca:\n"
        f"thal = {rf_drop['thal']:+.3f}, ca = {rf_drop['ca']:+.3f}"
    )
    ax_rel.text(
        72.0,
        0.041,
        rf_note,
        ha="center",
        va="center",
        fontsize=8.2,
        color="#6E3514",
        fontstyle="italic",
        bbox=dict(
            boxstyle="round,pad=0.30",
            facecolor="#FFF9F5",
            edgecolor="#E6B89C",
            linewidth=0.8,
        ),
        zorder=2,
    )

    ax_rel.axhline(0.0, color="#888888", linestyle=":", linewidth=1.0, zorder=1)

    for _, row in reliance_df.iterrows():
        feat = str(row["feature"])
        x_val = float(row["external_pooled_missing_pct"])
        y_val = float(row["logreg_perm_roc_auc_drop_mean"])
        is_full_only = feat in EXCLUDED_PORTABILITY_FEATURES

        color = OKABE_ITO["vermilion"] if is_full_only else OKABE_ITO["blue"]
        marker = "D" if is_full_only else "o"
        size = 95 if is_full_only else 72

        ax_rel.scatter(
            x_val,
            y_val,
            s=size,
            color=color,
            marker=marker,
            edgecolor="white",
            linewidth=1.0,
            zorder=4,
        )

    # Explicit data-coordinate label targets guaranteeing clean ladder spacing
    # for the tight Core-10 cluster around 8-10% missingness and zero overlaps.
    label_targets: dict[str, tuple[float, float, str, bool]] = {
        "ca": (94.0, 0.0578, "right", False),
        "thal": (78.4, 0.0258, "center", False),
        "slope": (50.1, 0.0155, "center", False),
        "cp": (4.5, 0.0282, "left", False),
        "sex": (4.5, 0.0217, "left", False),
        "thalach": (24.0, 0.0160, "left", True),
        "trestbps": (24.0, 0.0108, "left", True),
        "oldpeak": (24.0, 0.0056, "left", True),
        "exang": (-2.0, 0.0125, "right", True),
        "restecg": (-4.5, 0.0038, "right", True),
        "chol": (32.7, -0.0045, "center", True),
        "age": (-4.5, -0.0048, "right", True),
        "fbs": (14.6, -0.0062, "center", True),
    }

    for _, row in reliance_df.iterrows():
        feat = str(row["feature"])
        x_val = float(row["external_pooled_missing_pct"])
        y_val = float(row["logreg_perm_roc_auc_drop_mean"])
        is_full_only = feat in EXCLUDED_PORTABILITY_FEATURES

        tx, ty, ha, use_arrow = label_targets[feat]
        txt = f"{feat} ({x_val:.0f}%)" if is_full_only else feat
        arrowprops = (
            dict(arrowstyle="-", color="#999999", lw=0.75) if use_arrow else None
        )
        ax_rel.annotate(
            txt,
            xy=(x_val, y_val),
            xytext=(tx, ty),
            textcoords="data",
            ha=ha,
            va="center",
            fontsize=9.1 if is_full_only else 8.4,
            fontweight="bold" if is_full_only or feat in {"cp", "sex"} else "normal",
            color=OKABE_ITO["vermilion"] if is_full_only else "#222222",
            arrowprops=arrowprops,
            zorder=5,
        )

    legend_handles_a = [
        Line2D(
            [0],
            [0],
            marker="D",
            color="w",
            markerfacecolor=OKABE_ITO["vermilion"],
            markeredgecolor="white",
            markersize=8.5,
            label="Full-13 only (excluded)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=OKABE_ITO["blue"],
            markeredgecolor="white",
            markersize=8.0,
            label="Core-10 (retained)",
        ),
    ]
    ax_rel.legend(
        handles=legend_handles_a,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.99),
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=8.5,
    )

    ax_rel.set_xlim(-17.0, 108.0)
    ax_rel.set_ylim(-0.010, 0.073)
    ax_rel.set_xlabel("External Pooled Missingness Across 3 Hospitals (%)")
    ax_rel.set_ylabel("Cleveland OOF Permutation Importance\n(ROC-AUC Drop, Full-13 + LogReg)")
    ax_rel.grid(True, linestyle=":", color="#D5D5D5", zorder=0)
    ax_rel.spines["top"].set_visible(False)
    ax_rel.spines["right"].set_visible(False)
    ax_rel.set_title(
        "A. Reliance on Unavailable Clinical Tests", pad=12, loc="left"
    )

    # --- Panel B: Mean predicted risk vs. observed prevalence, per hospital ---
    # One column per hospital, in the same order as Figure 2. The black bar is
    # the observed prevalence. Each marker is one model's mean predicted risk
    # with its 95% bootstrap CI, dodged sideways so the four models do not
    # overlap. A marker below the bar means the model under-predicts risk.
    # Hospitals are separate groups, so no line connects them.
    cal_cohorts = [
        ("cleveland_cv", "Cleveland\n(5-fold CV)"),
        ("hungarian", "Hungary"),
        ("switzerland", "Switzerland"),
        ("va", "Long Beach VA"),
    ]
    cal_models = [
        "Full-13 + LogReg",
        "Core-10 + LogReg",
        "Full-13 + RF",
        "Core-10 + RF",
    ]
    offsets = np.array([-0.24, -0.08, 0.08, 0.24])
    x_centers = np.arange(len(cal_cohorts), dtype=float)

    # Cleveland CV is an out-of-fold estimate on the training hospital, not an
    # external test. Shade its column (as in Figure 2) and draw its markers open.
    ax_cal.axvspan(-0.5, 0.5, color="#F2F6FA", zorder=0)
    ax_cal.axvline(0.5, color="#888888", linestyle=":", linewidth=1.2, zorder=1)

    tick_labels = []
    for x, (c_key, c_label) in zip(x_centers, cal_cohorts):
        cohort_rows = metrics_df[metrics_df["cohort_key"] == c_key]
        obs_pct = 100.0 * float(cohort_rows["observed_prevalence"].iloc[0])
        ax_cal.hlines(
            obs_pct, x - 0.36, x + 0.36, color="#222222", linewidth=2.4, zorder=3
        )
        tick_labels.append(f"{c_label}\nobserved {obs_pct:.1f}%")

    for m_idx, model_label in enumerate(cal_models):
        style = MODEL_STYLES[model_label]
        color = str(style["color"])
        for x, (c_key, _) in zip(x_centers, cal_cohorts):
            row = metrics_df[
                (metrics_df["cohort_key"] == c_key)
                & (metrics_df["model_label"] == model_label)
            ].iloc[0]
            est = 100.0 * float(row["mean_pred_risk"])
            lo = 100.0 * float(row["mean_pred_risk_ci_low"])
            hi = 100.0 * float(row["mean_pred_risk_ci_high"])
            is_internal = row["evaluation_type"] == "internal_cv"
            ax_cal.errorbar(
                x + offsets[m_idx],
                est,
                yerr=[[max(0.0, est - lo)], [max(0.0, hi - est)]],
                fmt=str(style["marker"]),
                color=color,
                markerfacecolor="white" if is_internal else color,
                markeredgecolor=color if is_internal else "white",
                markeredgewidth=1.4 if is_internal else 0.9,
                markersize=7.6,
                elinewidth=1.8,
                capsize=3.5,
                capthick=1.3,
                zorder=4,
            )

    legend_handles_b = [
        Line2D(
            [0],
            [0],
            marker=str(MODEL_STYLES[label]["marker"]),
            color=str(MODEL_STYLES[label]["color"]),
            markeredgecolor="white",
            markersize=7.6,
            linestyle="none",
            label=str(MODEL_STYLES[label]["short"]),
        )
        for label in cal_models
    ]
    legend_handles_b.append(
        Line2D([0], [0], color="#222222", linewidth=2.4, label="Observed prevalence")
    )
    legend_handles_b.append(
        Line2D(
            [0],
            [0],
            marker="o",
            color="#666666",
            markerfacecolor="white",
            markeredgewidth=1.4,
            markersize=7.6,
            linestyle="none",
            label="Open marker: internal CV (out-of-fold)",
        )
    )
    # Legend below the axis, so it cannot cover any observed-prevalence bar
    ax_cal.legend(
        handles=legend_handles_b,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.155),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=8.3,
    )

    ax_cal.set_xticks(x_centers)
    ax_cal.set_xticklabels(tick_labels, fontsize=9.4)
    ax_cal.set_xlim(-0.5, len(cal_cohorts) - 0.5)
    ax_cal.set_ylim(0.0, 100.0)
    ax_cal.set_ylabel("Mean Predicted Disease Risk (%) with 95% CI")
    ax_cal.yaxis.grid(True, linestyle=":", color="#D5D5D5", zorder=0)
    ax_cal.spines["top"].set_visible(False)
    ax_cal.spines["right"].set_visible(False)
    ax_cal.set_title(
        "B. Mean Predicted Risk vs. Observed Prevalence", pad=12, loc="left"
    )

    fig.suptitle(
        "Shift Diagnostics: Feature Reliance and Calibration of Frozen Cleveland Models",
        fontsize=13.5,
        fontweight="bold",
        y=1.00,
    )

    out_path = FIGURES_DIR / "fig3_shift_diagnostics.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

