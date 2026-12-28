"""Load and save RUBICS v1-compatible .json and .xlsx settings files."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl import load_workbook

from .distribution_analysis import compute_income_weights
from .models import (
    CBAConfig,
    CustomFunction,
    DiscountRateSettings,
    DistributionAnalysisSettings,
    EventOutcome,
    ModelEvent,
    MonteCarloSettings,
    OutcomeScenarioSettings,
    PDFConfig,
    Parameter,
    PriceGroup,
    PriceLine,
    QuantityGroup,
    QuantityLine,
    QuantityScenario,
    ReferencePriceSettings,
)


def _as_str_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, list):
        return [str(v) for v in val]
    if isinstance(val, str):
        return [line for line in val.split("\n")]
    return [str(val)]


def _as_float_list(val: Any) -> list[float]:
    return [float(x) for x in _as_str_list(val) if str(x).strip() != ""]


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() == "true"


def _sorted_indexed_keys(d: dict[str, Any], prefix: str) -> list[tuple[int, str]]:
    items: list[tuple[int, str]] = []
    for k in d:
        if k.startswith(prefix):
            suffix = k[len(prefix) :]
            if suffix.isdigit():
                items.append((int(suffix), k))
    return sorted(items, key=lambda pair: pair[0])


def _pdf_from_dict(d: dict[str, Any]) -> PDFConfig:
    pdf_type = str(d.get("MC_PDF", "None") or "None")
    if pdf_type == "None":
        return PDFConfig(pdf_type="None")

    # Support both PDF_stdev (standard) and PDF_sigma (v1 xlsx typo)
    stdev = d.get("PDF_stdev", d.get("PDF_sigma"))
    xs = d.get("PDF_Xs")
    ys = d.get("PDF_Ys")

    return PDFConfig(
        pdf_type=pdf_type,
        pdf_min=d.get("PDF_min"),
        pdf_max=d.get("PDF_max"),
        pdf_mean=d.get("PDF_mean"),
        pdf_stdev=stdev,
        pdf_mode=d.get("PDF_mode"),
        pdf_median=d.get("PDF_median"),
        pdf_shape=d.get("PDF_shape"),
        pdf_scale=d.get("PDF_scale"),
        pdf_lambda=d.get("PDF_lambda"),
        pdf_xs=_as_str_list(xs) if xs is not None else None,
        pdf_ys=_as_str_list(ys) if ys is not None else None,
        rand_each_t=_parse_bool(d.get("PDF_rand_each_t", False)),
    )


def _pdf_to_dict(pdf: PDFConfig) -> dict[str, Any]:
    out: dict[str, Any] = {"MC_PDF": pdf.pdf_type or "None"}
    if not pdf.is_active():
        return out

    field_map = [
        ("PDF_min", pdf.pdf_min),
        ("PDF_max", pdf.pdf_max),
        ("PDF_mean", pdf.pdf_mean),
        ("PDF_stdev", pdf.pdf_stdev),
        ("PDF_mode", pdf.pdf_mode),
        ("PDF_median", pdf.pdf_median),
        ("PDF_shape", pdf.pdf_shape),
        ("PDF_scale", pdf.pdf_scale),
        ("PDF_lambda", pdf.pdf_lambda),
        ("PDF_Xs", pdf.pdf_xs),
        ("PDF_Ys", pdf.pdf_ys),
    ]
    for key, val in field_map:
        if val is not None and val != "":
            out[key] = val
    out["PDF_rand_each_t"] = bool(pdf.rand_each_t)
    return out


def config_from_dict(raw: dict[str, Any]) -> CBAConfig:
    """Parse a v1-compatible settings dictionary into a typed CBAConfig."""
    cfg = CBAConfig()

    # 1. Monte Carlo settings
    mc_raw = raw.get("monte_carlo_settings", {})
    if mc_raw:
        cfg.monte_carlo = MonteCarloSettings(
            seed=int(mc_raw.get("seed", 42)),
            n_simulations=int(mc_raw.get("n_simulations", 50000)),
        )

    # 2. Discount rate settings
    dr_raw = raw.get("discount_rate_settings", {})
    if dr_raw:
        cfg.discount_rate = DiscountRateSettings(
            method=str(dr_raw.get("discounting_method", "Constant")),
            discount_rate=float(dr_raw.get("discount_rate", 0.0)),
            discount_rate_sigma=float(
                dr_raw.get("discount_rate_sigma", dr_raw.get("discount_sigma", 0.0))
            ),
            step_ranges=_as_str_list(dr_raw.get("dr_step_range", [])),
            step_rates=_as_float_list(dr_raw.get("dr_step_rates", [])),
            step_thereafter=float(
                dr_raw.get("dr_step_thereafter", dr_raw.get("discount_step_thereafter", 0.0))
            ),
            pdf=_pdf_from_dict(dr_raw),
            comments=str(dr_raw.get("comments", "")),
        )

    # 3. Distribution analysis settings
    da_raw = raw.get("distribution_analysis_settings", {})
    if da_raw:
        if "subgroup_average_income" in da_raw and da_raw["subgroup_average_income"]:
            tbl = da_raw["subgroup_average_income"]
            geos = [str(g) for g in tbl[0][1:]]
            stks = [str(row[0]) for row in tbl[1:]]
            inc_mat = [[float(v) for v in row[1:]] for row in tbl[1:]]
            pop_inc = float(da_raw.get("population_average_income", 1.0))
            eta = float(da_raw.get("income_weighting_parameter", 0.0))
            cfg.distribution_analysis = DistributionAnalysisSettings(
                mode="income",
                stakeholders=stks,
                geographies=geos,
                weight_matrix=compute_income_weights(inc_mat, pop_inc, eta),
                population_average_income=pop_inc,
                income_weighting_parameter=eta,
                income_matrix=inc_mat,
            )
        elif "simple_weight_matrix" in da_raw and da_raw["simple_weight_matrix"]:
            tbl = da_raw["simple_weight_matrix"]
            geos = [str(g) for g in tbl[0][1:]]
            stks = [str(row[0]) for row in tbl[1:]]
            w_mat = [[float(v) for v in row[1:]] for row in tbl[1:]]
            cfg.distribution_analysis = DistributionAnalysisSettings(
                mode="simple",
                stakeholders=stks,
                geographies=geos,
                weight_matrix=w_mat,
            )

    # 4. Custom functions (support both 'functions' and v1 export alias 'function_settings')
    fnc_raw = raw.get("functions") or raw.get("function_settings") or {}
    for _, key in _sorted_indexed_keys(fnc_raw, "function_"):
        f_item = fnc_raw[key]
        cfg.functions.append(
            CustomFunction(
                id=str(f_item.get("ID", "")),
                x_values=_as_float_list(f_item.get("x_values", [])),
                y_values=_as_float_list(f_item.get("y_values", [])),
                interpolation_method=str(f_item.get("interpolation_method", "Linear")),
                smoothing_parameter=float(
                    f_item.get("smoothing_parameter", f_item.get("smoothing_factor", 0.0)) or 0.0
                ),
                comments=str(f_item.get("comments", "")),
            )
        )

    # 5. Parameters (support both 'parameters' and v1 export alias 'parameter_settings')
    par_raw = raw.get("parameters") or raw.get("parameter_settings") or {}
    for _, key in _sorted_indexed_keys(par_raw, "parameter_"):
        p_item = par_raw[key]
        cfg.parameters.append(
            Parameter(
                id=str(p_item.get("ID", "")),
                period_ranges=_as_str_list(p_item.get("period_range", [])),
                values=_as_str_list(p_item.get("value", p_item.get("values", []))),
                pdf=_pdf_from_dict(p_item),
                comments=str(p_item.get("comments", "")),
            )
        )

    # 6. Reference prices
    rp_raw = raw.get("reference_prices", {})
    if rp_raw:
        groups: list[PriceGroup] = []
        for _, g_key in _sorted_indexed_keys(rp_raw, "price_group_"):
            g_item = rp_raw[g_key]
            lines: list[PriceLine] = []
            for _, l_key in _sorted_indexed_keys(g_item, "price_line_"):
                l_item = g_item[l_key]
                lines.append(
                    PriceLine(
                        id=str(l_item.get("ID", "")),
                        units=str(l_item.get("units", "")),
                        nominal_value=l_item.get("nominal_value", ""),
                        currency=str(l_item.get("currency", "AUS")),
                        value_year=int(l_item.get("value_year", rp_raw.get("year", 2023))),
                        adjustment_factor=float(l_item.get("adjustment_factor", 1.0)),
                        pdf=_pdf_from_dict(l_item),
                        comments=str(l_item.get("comments", "")),
                    )
                )
            groups.append(
                PriceGroup(
                    id=str(g_item.get("ID", "")),
                    pdf=_pdf_from_dict(g_item),
                    lines=lines,
                )
            )
        cfg.reference_prices = ReferencePriceSettings(
            country=str(rp_raw.get("country", "Australia")),
            year=int(rp_raw.get("year", 2023)),
            currency_conversion_range=str(rp_raw.get("currency_conversion_range", "5 years")),
            currency_conversion_measure=str(rp_raw.get("currency_conversion_measure", "Median")),
            groups=groups,
        )

    # 7. Event model
    em_raw = raw.get("event_model", {})
    for _, e_key in _sorted_indexed_keys(em_raw, "event_"):
        e_item = em_raw[e_key]
        raw_deps = e_item.get("event_depends", [])
        if isinstance(raw_deps, str):
            deps = [raw_deps] if raw_deps.strip() else []
        elif isinstance(raw_deps, list):
            deps = [str(d) for d in raw_deps if str(d).strip()]
        else:
            deps = []

        outcomes: list[EventOutcome] = []
        for _, o_key in _sorted_indexed_keys(e_item, "outcome_"):
            o_item = e_item[o_key]
            scn_map: dict[int, OutcomeScenarioSettings] = {}
            for s_idx, s_key in _sorted_indexed_keys(o_item, "scenario_"):
                s_item = o_item[s_key]
                scn_map[s_idx] = OutcomeScenarioSettings(
                    period_ranges=_as_str_list(s_item.get("period_range", ["..."])),
                    outcome_weights=_as_str_list(s_item.get("outcome_weight", ["1.0"])),
                    periods_without_repeat=s_item.get("periods_without_repeat", 0),
                    max_repeats=s_item.get("max_repeats", "None"),
                )
            outcomes.append(EventOutcome(id=str(o_item.get("ID", "")), scenarios=scn_map))
        cfg.events.append(ModelEvent(id=str(e_item.get("ID", "")), depends_on=deps, outcomes=outcomes))

    # 8. Quantity scenarios
    qs_raw = raw.get("quantity_scenarios", {})
    for s_idx, s_key in _sorted_indexed_keys(qs_raw, "scenario_"):
        s_item = qs_raw[s_key]
        q_groups: list[QuantityGroup] = []
        for _, g_key in _sorted_indexed_keys(s_item, "quantity_group_"):
            g_item = s_item[g_key]
            q_lines: list[QuantityLine] = []
            for _, l_key in _sorted_indexed_keys(g_item, "quantity_line_"):
                l_item = g_item[l_key]
                q_lines.append(
                    QuantityLine(
                        id=str(l_item.get("ID", "")),
                        value=str(l_item.get("value", "")),
                        stakeholder_group=str(l_item.get("stakeholder_group", "")),
                        geographic_zone=str(l_item.get("geographic_zone", "")),
                        period_ranges=_as_str_list(l_item.get("period_range", [])),
                        quantities=_as_str_list(l_item.get("quantity", [])),
                        pdf=_pdf_from_dict(l_item),
                        outcome_dependency=str(l_item.get("outcome_dependency", "None") or "None"),
                        comments=str(l_item.get("comments", "")),
                    )
                )
            q_groups.append(
                QuantityGroup(
                    id=str(g_item.get("ID", "")),
                    group_value_type=str(g_item.get("group_value_type", "Costs")),
                    pdf=_pdf_from_dict(g_item),
                    lines=q_lines,
                )
            )
        cfg.scenarios.append(
            QuantityScenario(
                scenario_index=s_idx,
                description=str(s_item.get("scenario_description", "")),
                groups=q_groups,
            )
        )

    # Ensure Scenario 1+ inherit group_value_type from Scenario 0
    if len(cfg.scenarios) > 1:
        base_types = [g.group_value_type for g in cfg.scenarios[0].groups]
        for scn in cfg.scenarios[1:]:
            for idx, grp in enumerate(scn.groups):
                if idx < len(base_types):
                    grp.group_value_type = base_types[idx]

    return cfg


def config_to_dict(cfg: CBAConfig) -> dict[str, Any]:
    """Serialize a CBAConfig into a clean v1-compatible dictionary."""
    dr_dict: dict[str, Any] = {"discounting_method": cfg.discount_rate.method}
    if cfg.discount_rate.method == "Constant":
        dr_dict["discount_rate"] = cfg.discount_rate.discount_rate
    elif cfg.discount_rate.method == "Stepped":
        dr_dict["dr_step_range"] = list(cfg.discount_rate.step_ranges)
        dr_dict["dr_step_rates"] = list(cfg.discount_rate.step_rates)
        dr_dict["dr_step_thereafter"] = cfg.discount_rate.step_thereafter
    elif cfg.discount_rate.method == "Gamma time declining":
        dr_dict["discount_rate"] = cfg.discount_rate.discount_rate
        dr_dict["discount_rate_sigma"] = cfg.discount_rate.discount_rate_sigma
    dr_dict.update(_pdf_to_dict(cfg.discount_rate.pdf))
    if cfg.discount_rate.comments:
        dr_dict["comments"] = cfg.discount_rate.comments

    da_dict: dict[str, Any] = {}
    if cfg.distribution_analysis.has_data():
        header = [""] + list(cfg.distribution_analysis.geographies)
        if cfg.distribution_analysis.mode == "income" and cfg.distribution_analysis.income_matrix:
            da_dict["population_average_income"] = cfg.distribution_analysis.population_average_income
            da_dict["income_weighting_parameter"] = cfg.distribution_analysis.income_weighting_parameter
            da_dict["subgroup_average_income"] = [header] + [
                [stk] + list(row)
                for stk, row in zip(
                    cfg.distribution_analysis.stakeholders,
                    cfg.distribution_analysis.income_matrix,
                )
            ]
        else:
            da_dict["simple_weight_matrix"] = [header] + [
                [stk] + list(row)
                for stk, row in zip(
                    cfg.distribution_analysis.stakeholders,
                    cfg.distribution_analysis.weight_matrix,
                )
            ]

    functions_dict: dict[str, Any] = {}
    for idx, f in enumerate(cfg.functions, start=1):
        functions_dict[f"function_{idx}"] = {
            "ID": f.id,
            "x_values": list(f.x_values),
            "y_values": list(f.y_values),
            "interpolation_method": f.interpolation_method,
            "smoothing_parameter": f.smoothing_parameter,
            "comments": f.comments,
        }

    parameters_dict: dict[str, Any] = {}
    for idx, p in enumerate(cfg.parameters, start=1):
        p_entry: dict[str, Any] = {
            "ID": p.id,
            "period_range": list(p.period_ranges),
            "value": list(p.values),
        }
        p_entry.update(_pdf_to_dict(p.pdf))
        p_entry["comments"] = p.comments
        parameters_dict[f"parameter_{idx}"] = p_entry

    rp_dict: dict[str, Any] = {
        "country": cfg.reference_prices.country,
        "year": cfg.reference_prices.year,
        "currency_conversion_range": cfg.reference_prices.currency_conversion_range,
        "currency_conversion_measure": cfg.reference_prices.currency_conversion_measure,
    }
    for g_idx, grp in enumerate(cfg.reference_prices.groups, start=1):
        g_entry: dict[str, Any] = {"ID": grp.id}
        g_entry.update(_pdf_to_dict(grp.pdf))
        for l_idx, lin in enumerate(grp.lines, start=1):
            l_entry: dict[str, Any] = {
                "ID": lin.id,
                "units": lin.units,
                "nominal_value": lin.nominal_value,
                "currency": lin.currency,
                "value_year": lin.value_year,
                "adjustment_factor": lin.adjustment_factor,
            }
            l_entry.update(_pdf_to_dict(lin.pdf))
            l_entry["comments"] = lin.comments
            g_entry[f"price_line_{l_idx}"] = l_entry
        rp_dict[f"price_group_{g_idx}"] = g_entry

    em_dict: dict[str, Any] = {}
    for e_idx, ev in enumerate(cfg.events, start=1):
        e_entry: dict[str, Any] = {
            "ID": ev.id,
            "event_depends": list(ev.depends_on),
        }
        for o_idx, out in enumerate(ev.outcomes, start=1):
            o_entry: dict[str, Any] = {"ID": out.id}
            for s_idx, s_cfg in sorted(out.scenarios.items()):
                o_entry[f"scenario_{s_idx}"] = {
                    "period_range": list(s_cfg.period_ranges),
                    "outcome_weight": list(s_cfg.outcome_weights),
                    "periods_without_repeat": s_cfg.periods_without_repeat,
                    "max_repeats": s_cfg.max_repeats,
                }
            e_entry[f"outcome_{o_idx}"] = o_entry
        em_dict[f"event_{e_idx}"] = e_entry

    qs_dict: dict[str, Any] = {}
    for scn in cfg.scenarios:
        s_entry: dict[str, Any] = {"scenario_description": scn.description}
        for g_idx, grp in enumerate(scn.groups, start=1):
            g_entry = {
                "ID": grp.id,
                "group_value_type": grp.group_value_type,
            }
            g_entry.update(_pdf_to_dict(grp.pdf))
            for l_idx, lin in enumerate(grp.lines, start=1):
                l_entry = {
                    "ID": lin.id,
                    "value": lin.value,
                    "stakeholder_group": lin.stakeholder_group,
                    "geographic_zone": lin.geographic_zone,
                    "period_range": list(lin.period_ranges),
                    "quantity": list(lin.quantities),
                }
                l_entry.update(_pdf_to_dict(lin.pdf))
                l_entry["outcome_dependency"] = lin.outcome_dependency
                l_entry["comments"] = lin.comments
                g_entry[f"quantity_line_{l_idx}"] = l_entry
            s_entry[f"quantity_group_{g_idx}"] = g_entry
        qs_dict[f"scenario_{scn.scenario_index}"] = s_entry

    return {
        "monte_carlo_settings": {
            "seed": cfg.monte_carlo.seed,
            "n_simulations": cfg.monte_carlo.n_simulations,
        },
        "discount_rate_settings": dr_dict,
        "distribution_analysis_settings": da_dict,
        "functions": functions_dict,
        "parameters": parameters_dict,
        "reference_prices": rp_dict,
        "event_model": em_dict,
        "quantity_scenarios": qs_dict,
    }


def load_json(filepath: str | Path) -> CBAConfig:
    """Load a CBAConfig from a .json settings file."""
    with open(filepath, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return config_from_dict(raw)


def save_json(cfg: CBAConfig, filepath: str | Path) -> None:
    """Save a CBAConfig to a formatted .json settings file."""
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(config_to_dict(cfg), f, indent=4)


def dumps_json(cfg: CBAConfig) -> str:
    """Serialize a CBAConfig to a pretty-printed JSON string."""
    return json.dumps(config_to_dict(cfg), indent=4)


# ---------------------------------------------------------------------------
# Excel (.xlsx) v1 template loader
# ---------------------------------------------------------------------------

def _load_xlsx_tables(workbook, sheet_name: str) -> dict[str, pd.DataFrame]:
    table_dict: dict[str, pd.DataFrame] = {}
    if sheet_name not in workbook.sheetnames:
        return table_dict
    ws = workbook[sheet_name]
    for name, ref in ws.tables.items():
        data = ws[ref]
        content = [[cell.value for cell in row] for row in data]
        if not content:
            continue
        table_dict[name] = pd.DataFrame(content[1:], columns=content[0])
    return table_dict


def _clean_xlsx_str(val: Any, default: str = "") -> str:
    if val is None or pd.isna(val):
        return default
    s = str(val).strip()
    return s if s else default


def _parse_xlsx_pdf(source_table: pd.DataFrame, target: dict[str, Any], row: int, col: str) -> None:
    pdf_type = target.get("MC_PDF", "None")
    if not pdf_type or pd.isna(pdf_type) or pdf_type == "None":
        return
    raw_cell = source_table.loc[row, col]
    if raw_cell is None or pd.isna(raw_cell):
        return
    tokens: list[Any] = re.findall(r"\d+[.]?\d*|\w+", str(raw_cell))
    if not tokens:
        return
    if str(tokens[-1]).lower() == "true":
        tokens[-1] = True
    elif str(tokens[-1]).lower() == "false":
        tokens[-1] = False

    if pdf_type in ("Uniform", "Bounded normal-like") and len(tokens) >= 3:
        target["PDF_min"], target["PDF_max"], target["PDF_rand_each_t"] = tokens[:3]
    elif pdf_type in ("Triangular", "PERT") and len(tokens) >= 4:
        target["PDF_min"], target["PDF_mode"], target["PDF_max"], target["PDF_rand_each_t"] = tokens[:4]
    elif pdf_type in ("Folded normal", "Truncated normal") and len(tokens) >= 3:
        target["PDF_mean"], target["PDF_stdev"], target["PDF_rand_each_t"] = tokens[:3]
    elif pdf_type == "Exponential" and len(tokens) >= 2:
        target["PDF_lambda"], target["PDF_rand_each_t"] = tokens[:2]
    elif pdf_type == "Log-logistic" and len(tokens) >= 3:
        target["PDF_median"], target["PDF_shape"], target["PDF_rand_each_t"] = tokens[:3]
    elif pdf_type == "Log-normal" and len(tokens) >= 3:
        target["PDF_median"], target["PDF_stdev"], target["PDF_rand_each_t"] = tokens[:3]


def _safe_literal_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, list):
        return [str(v) for v in val]
    s = str(val).strip()
    if not s:
        return []
    try:
        parsed = ast.literal_eval(s)
        return [str(v) for v in parsed] if isinstance(parsed, list) else [str(parsed)]
    except (ValueError, SyntaxError):
        return [s]


def load_xlsx(filepath: str | Path) -> CBAConfig:
    """Load a CBAConfig from a v1-compatible .xlsx template workbook."""
    wb = load_workbook(filepath, data_only=True)
    raw: dict[str, Any] = {}

    # Monte Carlo Settings
    mc_tables = _load_xlsx_tables(wb, "Monte Carlo Settings")
    if "MC_settings" in mc_tables:
        raw["monte_carlo_settings"] = {
            "seed": mc_tables["MC_settings"].loc[0, "Input"],
            "n_simulations": mc_tables["MC_settings"].loc[1, "Input"],
        }

    # Discount Rate
    dr_tables = _load_xlsx_tables(wb, "Discount Rate")
    if "DR_settings" in dr_tables:
        dr_df = dr_tables["DR_settings"]
        method = dr_df.loc[0, "Input"]
        dr_dict: dict[str, Any] = {"discounting_method": method}
        if method == "Constant":
            dr_dict["discount_rate"] = dr_df.loc[1, "Input"]
        elif method == "Gamma time declining":
            dr_dict["discount_rate"] = dr_df.loc[1, "Input"]
            dr_dict["discount_rate_sigma"] = dr_df.loc[2, "Input"]
        elif method == "Stepped" and "DR_steps" in dr_tables:
            dr_dict["dr_step_range"] = dr_tables["DR_steps"]["dr_step_range"].tolist()
            dr_dict["dr_step_rates"] = dr_tables["DR_steps"]["dr_step_rates"].tolist()
            dr_dict["dr_step_thereafter"] = dr_df.loc[3, "Input"]
        dr_dict["MC_PDF"] = dr_df.loc[4, "Input"]
        _parse_xlsx_pdf(dr_df, dr_dict, 5, "Input")
        raw["discount_rate_settings"] = dr_dict

    # Distribution Analysis
    da_tables = _load_xlsx_tables(wb, "Distribution Analysis")
    if "DA_settings" in da_tables and "DA_matrix" in da_tables:
        da_mode = da_tables["DA_settings"].loc[0, "Input"]
        matrix = [da_tables["DA_matrix"].columns.values.tolist()] + da_tables["DA_matrix"].values.tolist()
        if da_mode == "Simple weight matrix":
            raw["distribution_analysis_settings"] = {"simple_weight_matrix": matrix}
        elif da_mode == "Income weight matrix":
            raw["distribution_analysis_settings"] = {
                "subgroup_average_income": matrix,
                "income_weighting_parameter": da_tables["DA_settings"].loc[1, "Input"],
                "population_average_income": da_tables["DA_settings"].loc[2, "Input"],
            }

    # Parameters
    par_tables = _load_xlsx_tables(wb, "Parameters")
    if "Parameter_settings" in par_tables:
        p_df = par_tables["Parameter_settings"]
        par_dict: dict[str, Any] = {}
        for idx in range(len(p_df)):
            if pd.isna(p_df.loc[idx, "parameter_id"]):
                continue
            entry: dict[str, Any] = {
                "ID": p_df.loc[idx, "parameter_id"],
                "period_range": _safe_literal_list(p_df.loc[idx, "period_range"]),
                "value": _safe_literal_list(p_df.loc[idx, "value"]),
                "MC_PDF": p_df.loc[idx, "MC_PDF"] or "None",
                "comments": p_df.loc[idx, "comments"] or "",
            }
            _parse_xlsx_pdf(p_df, entry, idx, "PDF_parameters")
            par_dict[f"parameter_{idx + 1}"] = entry
        raw["parameters"] = par_dict

    # Reference Prices
    pr_tables = _load_xlsx_tables(wb, "Reference Prices")
    if "PR_settings" in pr_tables and "PR_group" in pr_tables and "PR_line" in pr_tables:
        pr_set = pr_tables["PR_settings"]
        rp_dict: dict[str, Any] = {
            "country": pr_set.loc[0, "Input"],
            "year": pr_set.loc[1, "Input"],
            "currency_conversion_range": pr_set.loc[2, "Input"],
            "currency_conversion_measure": pr_set.loc[3, "Input"],
        }
        grp_df = pr_tables["PR_group"]
        lin_df = pr_tables["PR_line"]
        for g_idx in range(len(grp_df)):
            g_id = grp_df.loc[g_idx, "group_id"]
            g_entry: dict[str, Any] = {"ID": g_id, "MC_PDF": grp_df.loc[g_idx, "MC_PDF"] or "None"}
            _parse_xlsx_pdf(grp_df, g_entry, g_idx, "PDF_parameters")
            matched = lin_df[lin_df["group_under"] == g_id].reset_index(drop=True)
            for l_idx in range(len(matched)):
                l_entry: dict[str, Any] = {
                    "ID": matched.loc[l_idx, "line_id"],
                    "units": matched.loc[l_idx, "units"],
                    "nominal_value": matched.loc[l_idx, "nominal_value"],
                    "currency": matched.loc[l_idx, "currency"],
                    "value_year": matched.loc[l_idx, "value_year"],
                    "adjustment_factor": matched.loc[l_idx, "adjustment_factor"],
                    "MC_PDF": matched.loc[l_idx, "MC_PDF"] or "None",
                    "comments": matched.loc[l_idx, "comments"] or "",
                }
                _parse_xlsx_pdf(matched, l_entry, l_idx, "PDF_parameters")
                g_entry[f"price_line_{l_idx + 1}"] = l_entry
            rp_dict[f"price_group_{g_idx + 1}"] = g_entry
        raw["reference_prices"] = rp_dict

    # Event Model
    em_tables = _load_xlsx_tables(wb, "Event Model")
    if "Event_settings" in em_tables and "Outcome_settings0" in em_tables:
        ev_df = em_tables["Event_settings"]
        em_dict: dict[str, Any] = {}
        for e_idx in range(len(ev_df)):
            e_id = _clean_xlsx_str(ev_df.loc[e_idx, "event_id"])
            if not e_id:
                continue
            dep_str = _clean_xlsx_str(ev_df.loc[e_idx, "event_depends"])
            e_entry: dict[str, Any] = {
                "ID": e_id,
                "event_depends": [dep_str] if dep_str and dep_str.lower() != "none" else [],
            }
            base_outs = em_tables["Outcome_settings0"]
            matched_base = base_outs[base_outs["event_under"] == e_id].reset_index(drop=True)
            for o_idx in range(len(matched_base)):
                o_entry: dict[str, Any] = {"ID": matched_base.loc[o_idx, "outcome_id"]}
                s_idx = 0
                while f"Outcome_settings{s_idx}" in em_tables:
                    s_df = em_tables[f"Outcome_settings{s_idx}"]
                    m_scn = s_df[s_df["event_under"] == e_id].reset_index(drop=True)
                    o_entry[f"scenario_{s_idx}"] = {
                        "period_range": _safe_literal_list(m_scn.loc[o_idx, "period_range"]),
                        "outcome_weight": _safe_literal_list(m_scn.loc[o_idx, "outcome_weight"]),
                        "periods_without_repeat": m_scn.loc[o_idx, "periods_without_repeat"],
                        "max_repeats": m_scn.loc[o_idx, "max_repeats"],
                    }
                    s_idx += 1
                e_entry[f"outcome_{o_idx + 1}"] = o_entry
            em_dict[f"event_{e_idx + 1}"] = e_entry
        raw["event_model"] = em_dict

    # Quantity Scenarios
    qs_tables = _load_xlsx_tables(wb, "Quantity Scenarios")
    qs_dict: dict[str, Any] = {}
    s_idx = 0
    while f"QS_settings{s_idx}" in qs_tables:
        s_entry: dict[str, Any] = {
            "scenario_description": qs_tables[f"QS_settings{s_idx}"].loc[1, "Input"] or ""
        }
        g_df = qs_tables[f"QS_group{s_idx}"]
        l_df = qs_tables[f"QS_line{s_idx}"]
        for g_idx in range(len(g_df)):
            g_id = g_df.loc[g_idx, "group_id"]
            g_entry = {
                "ID": g_id,
                "group_value_type": g_df.loc[g_idx, "group_type"],
                "MC_PDF": g_df.loc[g_idx, "MC_PDF"] or "None",
            }
            _parse_xlsx_pdf(g_df, g_entry, g_idx, "PDF_parameters")
            matched_l = l_df[l_df["group_under"] == g_id].reset_index(drop=True)
            for l_idx in range(len(matched_l)):
                l_entry = {
                    "ID": matched_l.loc[l_idx, "line_id"],
                    "value": matched_l.loc[l_idx, "value"],
                    "geographic_zone": matched_l.loc[l_idx, "geographic_zone"],
                    "stakeholder_group": matched_l.loc[l_idx, "stakeholder_group"],
                    "period_range": _safe_literal_list(matched_l.loc[l_idx, "period_range"]),
                    "quantity": _safe_literal_list(matched_l.loc[l_idx, "quantity"]),
                    "MC_PDF": matched_l.loc[l_idx, "MC_PDF"] or "None",
                    "outcome_dependency": matched_l.loc[l_idx, "outcome_dependency"] or "None",
                    "comments": "",
                }
                _parse_xlsx_pdf(matched_l, l_entry, l_idx, "PDF_parameters")
                g_entry[f"quantity_line_{l_idx + 1}"] = l_entry
            s_entry[f"quantity_group_{g_idx + 1}"] = g_entry
        qs_dict[f"scenario_{s_idx}"] = s_entry
        s_idx += 1
    raw["quantity_scenarios"] = qs_dict

    return config_from_dict(raw)
