"""Two-level Monte Carlo sensitivity analysis for RUBICS v2.

Implements complementary sensitivity analysis methods following Frey & Patil (2002),
"Identification and Review of Sensitivity Analysis Methods", Risk Analysis, 22(3),
553-578, and standard probabilistic risk/CBA practice:

- Level 1 (Line Items): Exact covariance-based NPV variance share (summing to 100%
  without OLS collinearity issues), standardized impact, Spearman rank correlation,
  and conditional-mean NPV swing (bottom 10% vs. top 10%).
- Level 2 (Model Inputs): Standardized Regression Coefficients (SRC) with mapped
  dollar-per-SD impact and model R^2, Spearman rank correlation, and conditional-mean
  NPV swing across all uncertain upstream drivers (discount rate, parameters,
  reference prices, quantity multipliers, and event outcome frequencies).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .results import ResultsOptions, _prepare_filtered_table, compute_scenario_npv
from .simulation import SimulationRun


LINE_ITEM_METRICS = [
    "Conditional Mean ($)",
    "Variance Share (%)",
    "Spearman Rank",
]

MODEL_INPUT_METRICS = [
    "Conditional Mean ($)",
    "Spearman Rank",
    "Standardized Regression (SRC)",
]

FREY_CITATION = (
    "Methodology informed by Frey, H. C., & Patil, S. R. (2002). "
    "Identification and Review of Sensitivity Analysis Methods. "
    "Risk Analysis, 22(3), 553-578."
)


@dataclass
class SensitivityResult:
    """Container for a single sensitivity analysis run (Line Items or Model Inputs)."""

    level: str  # "Line Items" or "Model Inputs"
    scenario: int
    n_simulations: int
    npv_values: np.ndarray
    npv_mean: float
    npv_std: float
    table: pd.DataFrame
    input_series: dict[str, np.ndarray]
    r_squared: float | None = None
    note: str = ""


def _is_uncertain(arr: np.ndarray, tol: float = 1e-12) -> bool:
    arr = np.asarray(arr, dtype=float)
    if arr.size < 2 or not np.all(np.isfinite(arr)):
        return False
    return float(np.std(arr)) > tol


def _spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    if not (_is_uncertain(x) and _is_uncertain(y)):
        return 0.0
    res = spearmanr(x, y)
    val = float(res.statistic)
    return 0.0 if np.isnan(val) else val


def _conditional_mean_swing(
    x: np.ndarray,
    y: np.ndarray,
    quantile_frac: float = 0.10,
) -> tuple[float, float, float]:
    """Compute mean NPV in the lowest vs. highest quantile of input x.

    Using quantile thresholds (x <= q_low, x >= q_high) avoids arbitrary tie-breaking
    bias on discrete or binary inputs such as event counts.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    q_low = float(np.quantile(x, quantile_frac))
    q_high = float(np.quantile(x, 1.0 - quantile_frac))

    low_mask = x <= q_low
    high_mask = x >= q_high

    low_mean = float(np.mean(y[low_mask])) if np.any(low_mask) else float(np.mean(y))
    high_mean = float(np.mean(y[high_mask])) if np.any(high_mask) else float(np.mean(y))
    return low_mean, high_mean, high_mean - low_mean


def _standardized_regression(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Run SVD-backed OLS on standardized X and y, returning (SRC betas, R^2)."""
    n_samples, n_features = X.shape
    if n_features == 0 or not _is_uncertain(y):
        return np.zeros(n_features, dtype=float), 0.0

    y_std = float(np.std(y))
    z_y = (y - float(np.mean(y))) / y_std

    x_means = np.mean(X, axis=0)
    x_stds = np.std(X, axis=0)
    safe_stds = np.where(x_stds > 1e-12, x_stds, 1.0)
    Z_x = (X - x_means) / safe_stds

    beta, _, _, _ = np.linalg.lstsq(Z_x, z_y, rcond=None)
    y_hat = Z_x @ beta
    ss_res = float(np.sum((z_y - y_hat) ** 2))
    ss_tot = float(np.sum(z_y**2))
    r_sq = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    r_sq = float(np.clip(r_sq, 0.0, 1.0))
    return beta, r_sq


def _effective_discount_rate_pct(discount_factors: np.ndarray) -> np.ndarray:
    """Convert (n_sims, n_periods) discount factors into an effective annual rate (%)."""
    df = np.asarray(discount_factors, dtype=float)
    if df.ndim != 2 or df.shape[1] <= 1:
        return np.zeros(df.shape[0], dtype=float)

    t_idx = np.arange(1, df.shape[1], dtype=float)
    pos_df = np.clip(df[:, 1:], 1e-12, None)
    implied_rates = np.power(1.0 / pos_df, 1.0 / t_idx[None, :]) - 1.0
    return np.mean(implied_rates, axis=1) * 100.0


def compute_line_item_sensitivity(
    sim_run: SimulationRun,
    scenario: int,
    options: ResultsOptions | None = None,
    quantile_frac: float = 0.10,
) -> SensitivityResult:
    """Rank CBA Benefit and Cost line items by their contribution to NPV uncertainty."""
    opts = options or ResultsOptions()
    df = _prepare_filtered_table(sim_run, opts)
    scn_df = df.loc[df["scenario"] == scenario].copy()

    # Drop zero sentinel rows added for pivot formatting
    scn_df = scn_df.loc[~((scn_df["group_id"] == "") & (scn_df["line_id"] == ""))]

    ben = scn_df.loc[scn_df["type"] == "Benefits", "discounted_total_value"].tolist()
    cst = scn_df.loc[scn_df["type"] == "Costs", "discounted_total_value"].tolist()
    ben_sum = np.sum(ben, axis=0) if ben else np.zeros(sim_run.n_simulations, dtype=float)
    cst_sum = np.sum(cst, axis=0) if cst else np.zeros(sim_run.n_simulations, dtype=float)
    npv_vals = np.asarray(ben_sum - cst_sum, dtype=float)

    npv_mean = float(np.mean(npv_vals))
    npv_std = float(np.std(npv_vals))
    npv_var = float(np.var(npv_vals))

    empty_cols = [
        "Item",
        "Type",
        "Variance Share (%)",
        "Std. Impact (SD/SD)",
        "Spearman Rank",
        "Low Mean (NPV)",
        "High Mean (NPV)",
        "Conditional Swing ($)",
    ]

    if npv_var <= 1e-12:
        return SensitivityResult(
            level="Line Items",
            scenario=scenario,
            n_simulations=sim_run.n_simulations,
            npv_values=npv_vals,
            npv_mean=npv_mean,
            npv_std=npv_std,
            table=pd.DataFrame(columns=empty_cols),
            input_series={},
            r_squared=None,
            note="NPV has zero variance in this scenario (all active inputs are deterministic).",
        )

    records: list[dict[str, object]] = []
    input_series: dict[str, np.ndarray] = {}

    for _, row in scn_df.iterrows():
        raw_pv = np.asarray(row["discounted_total_value"], dtype=float)
        if not _is_uncertain(raw_pv):
            continue

        item_type = str(row["type"])
        sign = 1.0 if item_type == "Benefits" else -1.0
        signed_pv = sign * raw_pv

        grp_lbl = str(row["group_id"]).strip()
        lin_lbl = str(row["line_id"]).strip()
        label = f"{grp_lbl}: {lin_lbl}" if grp_lbl else lin_lbl
        if label in input_series:
            label = f"{label} ({item_type})"

        cov_val = float(np.cov(signed_pv, npv_vals, ddof=0)[0, 1])
        var_share_pct = 100.0 * cov_val / npv_var
        std_impact = sign * float(np.std(raw_pv)) / npv_std
        rho = _spearman_rho(raw_pv, npv_vals)
        low_m, high_m, swing = _conditional_mean_swing(raw_pv, npv_vals, quantile_frac)

        input_series[label] = raw_pv
        records.append(
            {
                "Item": label,
                "Type": item_type,
                "Variance Share (%)": var_share_pct,
                "Std. Impact (SD/SD)": std_impact,
                "Spearman Rank": rho,
                "Low Mean (NPV)": low_m,
                "High Mean (NPV)": high_m,
                "Conditional Swing ($)": swing,
            }
        )

    if not records:
        return SensitivityResult(
            level="Line Items",
            scenario=scenario,
            n_simulations=sim_run.n_simulations,
            npv_values=npv_vals,
            npv_mean=npv_mean,
            npv_std=npv_std,
            table=pd.DataFrame(columns=empty_cols),
            input_series={},
            r_squared=1.0,
            note="No uncertain line items found for this scenario.",
        )

    table = pd.DataFrame.from_records(records)
    table = table.reindex(table["Variance Share (%)"].abs().sort_values(ascending=False).index).reset_index(
        drop=True
    )

    return SensitivityResult(
        level="Line Items",
        scenario=scenario,
        n_simulations=sim_run.n_simulations,
        npv_values=npv_vals,
        npv_mean=npv_mean,
        npv_std=npv_std,
        table=table,
        input_series=input_series,
        r_squared=1.0,
        note=(
            "Variance Share (%) is the exact covariance decomposition Cov(±Line, NPV) / Var(NPV), "
            "summing to 100% even when line items share common drivers."
        ),
    )


def _extract_model_inputs(
    sim_run: SimulationRun,
    scenario: int,
    options: ResultsOptions,
) -> list[tuple[str, str, np.ndarray]]:
    """Collect all uncertain upstream drivers as (label, category, 1D_array) tuples."""
    drivers: list[tuple[str, str, np.ndarray]] = []
    seen_labels: set[str] = set()

    def _add(label: str, category: str, values: np.ndarray) -> None:
        arr = np.asarray(values, dtype=float)
        if not _is_uncertain(arr):
            return
        unique_lbl = label
        suffix = 2
        while unique_lbl in seen_labels:
            unique_lbl = f"{label} ({suffix})"
            suffix += 1
        seen_labels.add(unique_lbl)
        drivers.append((unique_lbl, category, arr))

    # 1. Discount rate
    eff_dr = _effective_discount_rate_pct(sim_run.discount_factors)
    _add("Discount Rate (%)", "Discount Rate", eff_dr)

    # 2. User parameters (excluding time index 't')
    for p_id, arr in sim_run.parameter_arrays.items():
        if p_id == "t":
            continue
        _add(f"Param: {p_id}", "Parameter", np.mean(arr, axis=1))

    # 3. Reference prices (group & line Monte Carlo multipliers)
    if not sim_run.price_table.empty:
        rp_groups = sim_run.config.reference_prices.groups
        seen_pg: set[int] = set()
        for _, row in sim_run.price_table.iterrows():
            g_idx = int(row["group"])
            if g_idx not in seen_pg and "group_monte_carlo_sims" in row:
                seen_pg.add(g_idx)
                grp_name = (
                    rp_groups[g_idx - 1].id
                    if 0 <= g_idx - 1 < len(rp_groups) and rp_groups[g_idx - 1].id
                    else f"Group {g_idx}"
                )
                _add(
                    f"Price Group: {grp_name}",
                    "Price Group",
                    np.mean(row["group_monte_carlo_sims"], axis=1),
                )
            if "line_monte_carlo_sims" in row:
                _add(
                    f"Price: {row['value']}",
                    "Reference Price",
                    np.mean(row["line_monte_carlo_sims"], axis=1),
                )

    # 4. Quantity multipliers (active scenario, plus Scenario 0 if Net of Scenario 0)
    active_scns = [scenario]
    if options.net_of_scenario_0 == "Yes" and scenario != 0 and 0 in sim_run.scenario_indices:
        active_scns.append(0)

    q_df = sim_run.quantity_stream_table
    if not q_df.empty:
        seen_qg: set[tuple[int, int]] = set()
        for scn in active_scns:
            scn_tag = " [Scn 0]" if (scn == 0 and scenario != 0) else ""
            sub = q_df.loc[q_df["scenario"] == scn]
            for _, row in sub.iterrows():
                g_key = (scn, int(row["group"]))
                if g_key not in seen_qg and "group_monte_carlo_sims" in row:
                    seen_qg.add(g_key)
                    _add(
                        f"Qty Group: {row['group_id']}{scn_tag}",
                        "Quantity Group",
                        np.mean(row["group_monte_carlo_sims"], axis=1),
                    )
                if "line_monte_carlo_sims" in row:
                    _add(
                        f"Qty: {row['group_id']} / {row['line_id']}{scn_tag}",
                        "Quantity Line",
                        np.mean(row["line_monte_carlo_sims"], axis=1),
                    )

    # 5. Event outcomes (total periods occurred per simulation)
    if not sim_run.event_outcome_table.empty:
        ev_df = sim_run.event_outcome_table
        for scn in active_scns:
            scn_tag = " [Scn 0]" if (scn == 0 and scenario != 0) else ""
            sub = ev_df.loc[(ev_df["scenario"] == scn) & (ev_df["event_id"] != "None")]
            for _, row in sub.iterrows():
                counts = np.sum(np.asarray(row["outcome_monte_carlo_sims"], dtype=float), axis=1)
                _add(
                    f"Event: {row['event_id']} -> {row['outcome_id']}{scn_tag}",
                    "Event Outcome",
                    counts,
                )

    return drivers


def compute_input_sensitivity(
    sim_run: SimulationRun,
    scenario: int,
    options: ResultsOptions | None = None,
    quantile_frac: float = 0.10,
) -> SensitivityResult:
    """Rank uncertain upstream model inputs by their impact on scenario NPV."""
    opts = options or ResultsOptions()
    npv_vals = np.asarray(compute_scenario_npv(sim_run, scenario, opts), dtype=float)
    npv_mean = float(np.mean(npv_vals))
    npv_std = float(np.std(npv_vals))

    empty_cols = [
        "Input",
        "Category",
        "Spearman Rank",
        "Standardized Regression (SRC)",
        "Mapped Impact ($/SD)",
        "Low Mean (NPV)",
        "High Mean (NPV)",
        "Conditional Swing ($)",
    ]

    if not _is_uncertain(npv_vals):
        return SensitivityResult(
            level="Model Inputs",
            scenario=scenario,
            n_simulations=sim_run.n_simulations,
            npv_values=npv_vals,
            npv_mean=npv_mean,
            npv_std=npv_std,
            table=pd.DataFrame(columns=empty_cols),
            input_series={},
            r_squared=None,
            note="NPV has zero variance in this scenario (all active inputs are deterministic).",
        )

    drivers = _extract_model_inputs(sim_run, scenario, opts)
    if not drivers:
        return SensitivityResult(
            level="Model Inputs",
            scenario=scenario,
            n_simulations=sim_run.n_simulations,
            npv_values=npv_vals,
            npv_mean=npv_mean,
            npv_std=npv_std,
            table=pd.DataFrame(columns=empty_cols),
            input_series={},
            r_squared=None,
            note="No uncertain upstream model inputs detected for this scenario.",
        )

    X = np.column_stack([arr for _, _, arr in drivers])
    betas, r_sq = _standardized_regression(X, npv_vals)

    records: list[dict[str, object]] = []
    input_series: dict[str, np.ndarray] = {}

    for (label, category, arr), beta in zip(drivers, betas):
        rho = _spearman_rho(arr, npv_vals)
        low_m, high_m, swing = _conditional_mean_swing(arr, npv_vals, quantile_frac)
        input_series[label] = arr
        records.append(
            {
                "Input": label,
                "Category": category,
                "Spearman Rank": rho,
                "Standardized Regression (SRC)": float(beta),
                "Mapped Impact ($/SD)": float(beta) * npv_std,
                "Low Mean (NPV)": low_m,
                "High Mean (NPV)": high_m,
                "Conditional Swing ($)": swing,
            }
        )

    table = pd.DataFrame.from_records(records)
    table = table.reindex(table["Spearman Rank"].abs().sort_values(ascending=False).index).reset_index(
        drop=True
    )

    if r_sq < 0.70:
        note = (
            f"Linear regression fit R² = {r_sq:.3f} (< 0.70), indicating nonlinearities, "
            "interactions, or discrete event effects. Prefer Spearman Rank, Conditional Mean, "
            "and Scatter Plots over linear SRC."
        )
    else:
        note = f"Linear regression fit R² = {r_sq:.3f} across {len(drivers)} uncertain inputs."

    return SensitivityResult(
        level="Model Inputs",
        scenario=scenario,
        n_simulations=sim_run.n_simulations,
        npv_values=npv_vals,
        npv_mean=npv_mean,
        npv_std=npv_std,
        table=table,
        input_series=input_series,
        r_squared=r_sq,
        note=note,
    )


def format_sensitivity_table(result: SensitivityResult) -> str:
    """Format a SensitivityResult as a clean monospace report string."""
    header = [
        f"Sensitivity Analysis ({result.level}) — Scenario {result.scenario}",
        f"NPV Mean: {result.npv_mean:,.2f}   |   NPV Std. Dev.: {result.npv_std:,.2f}   |   Simulations: {result.n_simulations}",
    ]
    if result.note:
        header.append(result.note)
    header.append("")

    if result.table.empty:
        header.append("(No uncertain drivers to display.)")
    else:
        disp = result.table.copy()
        for col in disp.columns:
            if col in ("Item", "Input", "Type", "Category"):
                continue
            if "($)" in col or "(NPV)" in col or "($/SD)" in col:
                disp[col] = disp[col].map(lambda v: f"{v:,.2f}")
            elif "(%)" in col:
                disp[col] = disp[col].map(lambda v: f"{v:.1f}%")
            else:
                disp[col] = disp[col].map(lambda v: f"{v:+.3f}")
        header.append(disp.to_string(index=False))

    header.append("")
    header.append(FREY_CITATION)
    return "\n".join(header)


def render_tornado_chart(
    ax,
    result: SensitivityResult,
    metric: str = "Conditional Mean ($)",
    top_n: int = 12,
) -> None:
    """Plot a horizontal tornado chart of top sensitivity drivers on a Matplotlib Axes."""
    ax.cla()
    if result.table.empty:
        ax.set_title(f"Sensitivity Tornado — Scenario {result.scenario}")
        ax.text(0.5, 0.5, result.note or "No uncertain inputs to plot.", ha="center", va="center", transform=ax.transAxes)
        return

    name_col = "Item" if "Item" in result.table.columns else "Input"
    df = result.table.copy()

    if metric == "Conditional Mean ($)":
        sort_col = "Conditional Swing ($)"
        df = df.reindex(df[sort_col].abs().sort_values(ascending=False).index).head(top_n)
        df = df.iloc[::-1]  # largest impact at top

        labels = df[name_col].tolist()
        y_pos = np.arange(len(labels))
        base = result.npv_mean
        lows = df["Low Mean (NPV)"].to_numpy(dtype=float)
        highs = df["High Mean (NPV)"].to_numpy(dtype=float)

        ax.barh(y_pos, lows - base, left=base, height=0.6, color="#d9534f", alpha=0.85, label="Input Low (Bottom 10%)")
        ax.barh(y_pos, highs - base, left=base, height=0.6, color="#2b7bba", alpha=0.85, label="Input High (Top 10%)")
        ax.axvline(base, color="#222222", linestyle="--", linewidth=1.0, label=f"Mean NPV ({base:,.0f})")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Conditional Mean NPV")
        ax.set_title(f"Tornado: {result.level} — Scenario {result.scenario}")
        ax.legend(loc="best", fontsize=7)
        ax.grid(axis="x", linestyle=":", alpha=0.5)
    else:
        if metric not in df.columns:
            metric = df.columns[2]
        df = df.reindex(df[metric].abs().sort_values(ascending=False).index).head(top_n)
        df = df.iloc[::-1]

        labels = df[name_col].tolist()
        y_pos = np.arange(len(labels))
        vals = df[metric].to_numpy(dtype=float)
        colors = ["#2b7bba" if v >= 0 else "#d9534f" for v in vals]

        ax.barh(y_pos, vals, height=0.6, color=colors, alpha=0.88)
        ax.axvline(0.0, color="#222222", linewidth=0.9)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel(metric)

        title = f"Tornado ({metric}) — Scenario {result.scenario}"
        if metric == "Standardized Regression (SRC)" and result.r_squared is not None:
            title += f"  [R² = {result.r_squared:.3f}]"
        ax.set_title(title, fontsize=9)
        if metric in ("Spearman Rank", "Standardized Regression (SRC)"):
            max_abs = max(1.0, float(np.max(np.abs(vals))) * 1.1)
            ax.set_xlim(-max_abs, max_abs)
        ax.grid(axis="x", linestyle=":", alpha=0.5)

    ax.figure.tight_layout()


def render_scatter_plot(
    ax,
    result: SensitivityResult,
    item_label: str,
) -> None:
    """Plot input value vs. NPV scatter with linear trendline to spot nonlinearities."""
    ax.cla()
    if item_label not in result.input_series or result.table.empty:
        ax.set_title("Scatter Plot")
        ax.text(0.5, 0.5, "Select an uncertain input to inspect.", ha="center", va="center", transform=ax.transAxes)
        return

    x = result.input_series[item_label]
    y = result.npv_values
    rho = _spearman_rho(x, y)

    ax.scatter(x, y, s=14, alpha=0.45, color="#2b7bba", edgecolors="none")
    ax.axhline(result.npv_mean, color="#555555", linestyle="--", linewidth=0.9, label="Mean NPV")

    if _is_uncertain(x):
        slope, intercept = np.polyfit(x, y, 1)
        x_line = np.linspace(float(np.min(x)), float(np.max(x)), 50)
        ax.plot(x_line, slope * x_line + intercept, color="#d9534f", linewidth=1.4, label="Linear fit")

    ax.set_xlabel(item_label, fontsize=8)
    ax.set_ylabel("Scenario NPV", fontsize=8)
    ax.set_title(f"{item_label} vs. NPV (Spearman ρ = {rho:+.3f})", fontsize=9)
    ax.legend(loc="best", fontsize=7)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.figure.tight_layout()


def export_sensitivity_csv(result: SensitivityResult, filepath: str | Path) -> Path:
    """Export the ranked sensitivity analysis table to CSV."""
    out = Path(filepath)
    result.table.to_csv(out, index=False)
    return out
