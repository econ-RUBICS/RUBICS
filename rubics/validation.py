"""Pre-flight validation for CBAConfig models before running simulations."""

from __future__ import annotations

from .expressions import extract_parameter_dependencies
from .models import CBAConfig, PDFConfig


def _try_float(val: object) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def _validate_period_ranges(
    label: str,
    ranges: list[str],
    values: list[str] | None,
    allow_shorthand: bool = False,
) -> list[str]:
    errors: list[str] = []
    if values is not None and len(ranges) != len(values):
        errors.append(
            f"{label}: number of period ranges ({len(ranges)}) does not match number of expressions ({len(values)})."
        )
    for idx, pr_raw in enumerate(ranges, start=1):
        pr = str(pr_raw).strip()
        if not pr:
            continue
        if allow_shorthand and pr in ("...", "…", "<<<"):
            continue
        if pr in ("...", "…"):
            continue
        parts = [p.strip() for p in pr.split(",")]
        if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
            errors.append(f"{label} (line {idx}): invalid period range '{pr}' (expected 'start,end').")
            continue
        start, end = int(parts[0]), int(parts[1])
        if start > end:
            errors.append(f"{label} (line {idx}): period range start ({start}) is greater than end ({end}).")
    return errors


def _validate_pdf(label: str, pdf: PDFConfig) -> list[str]:
    errors: list[str] = []
    if not pdf.is_active():
        return errors

    t = pdf.pdf_type
    lo = _try_float(pdf.pdf_min)
    hi = _try_float(pdf.pdf_max)
    mode = _try_float(pdf.pdf_mode)
    stdev = _try_float(pdf.pdf_stdev)
    lam = _try_float(pdf.pdf_lambda)
    shape = _try_float(pdf.pdf_shape)
    med = _try_float(pdf.pdf_median)

    if t in ("Uniform", "Bounded normal-like"):
        if lo is not None and hi is not None and lo >= hi:
            errors.append(f"{label} ({t}): PDF min ({lo}) must be less than PDF max ({hi}).")
    elif t in ("Triangular", "PERT"):
        if lo is not None and hi is not None and lo >= hi:
            errors.append(f"{label} ({t}): PDF min ({lo}) must be less than PDF max ({hi}).")
        if lo is not None and mode is not None and mode < lo:
            errors.append(f"{label} ({t}): PDF mode ({mode}) cannot be less than PDF min ({lo}).")
        if hi is not None and mode is not None and mode > hi:
            errors.append(f"{label} ({t}): PDF mode ({mode}) cannot exceed PDF max ({hi}).")
    elif t in ("Folded normal", "Truncated normal", "Log-normal"):
        if stdev is not None and stdev <= 0:
            errors.append(f"{label} ({t}): PDF sigma ({stdev}) must be positive.")
    elif t == "Exponential":
        if lam is not None and lam <= 0:
            errors.append(f"{label} ({t}): PDF rate lambda ({lam}) must be positive.")
    elif t == "Log-logistic":
        if shape is not None and shape <= 0:
            errors.append(f"{label} ({t}): PDF shape ({shape}) must be positive.")
        if med is not None and med <= 0:
            errors.append(f"{label} ({t}): PDF median ({med}) must be positive.")
    elif t == "Custom Kinked PDF":
        xs = pdf.pdf_xs or []
        ys = pdf.pdf_ys or []
        if len(xs) < 2 or len(xs) != len(ys):
            errors.append(f"{label} (Custom Kinked PDF): requires at least 2 matching x and y points.")
        else:
            y_floats = [_try_float(v) for v in ys]
            if all(v is not None for v in y_floats) and any(v < 0 for v in y_floats):  # type: ignore[operator]
                errors.append(f"{label} (Custom Kinked PDF): y values cannot be negative.")
    return errors


def validate_config(cfg: CBAConfig) -> list[str]:
    """Return a list of human-readable validation error messages (empty list means valid)."""
    errors: list[str] = []

    # 1. Monte Carlo settings
    if cfg.monte_carlo.n_simulations < 1:
        errors.append("Monte Carlo: number of simulations must be at least 1.")

    # 2. Discount rate
    dr = cfg.discount_rate
    if dr.method == "Stepped":
        if not dr.step_ranges:
            errors.append("Discount Rate (Stepped): at least one step range is required.")
        errors.extend(
            _validate_period_ranges(
                "Discount Rate (Stepped)",
                dr.step_ranges,
                [str(r) for r in dr.step_rates],
            )
        )
    elif dr.method == "Gamma time declining":
        if dr.discount_rate < 0 or dr.discount_rate_sigma < 0:
            errors.append("Discount Rate (Gamma): discount rate and sigma must be non-negative.")
    errors.extend(_validate_pdf("Discount Rate", dr.pdf))

    # 3. Custom functions
    func_ids: set[str] = set()
    for idx, f in enumerate(cfg.functions, start=1):
        if not f.id.strip():
            errors.append(f"Function {idx}: Function ID cannot be empty.")
            continue
        if f.id in func_ids:
            errors.append(f"Function '{f.id}': duplicate Function ID.")
        func_ids.add(f.id)
        if len(f.x_values) < 2 or len(f.x_values) != len(f.y_values):
            errors.append(f"Function '{f.id}': requires at least 2 matching x and y values.")
        elif f.interpolation_method in ("Cubic spline", "Akima", "Smoothed cubic spline"):
            if any(b <= a for a, b in zip(f.x_values, f.x_values[1:])):
                errors.append(
                    f"Function '{f.id}': x values must be strictly increasing for {f.interpolation_method}."
                )

    # 4. Parameters
    param_ids: set[str] = {"t"}
    seen_params: set[str] = set()
    for idx, p in enumerate(cfg.parameters, start=1):
        if not p.id.strip():
            errors.append(f"Parameter {idx}: Parameter ID cannot be empty.")
            continue
        if p.id in seen_params:
            errors.append(f"Parameter '{p.id}': duplicate Parameter ID.")
        seen_params.add(p.id)
        param_ids.add(p.id)
        errors.extend(_validate_period_ranges(f"Parameter '{p.id}'", p.period_ranges, p.values))
        errors.extend(_validate_pdf(f"Parameter '{p.id}'", p.pdf))

    # Check parameter references & cycles
    dep_graph: dict[str, set[str]] = {}
    for p in cfg.parameters:
        if not p.id.strip():
            continue
        deps = extract_parameter_dependencies(p.values, func_ids)
        unknown = deps - param_ids
        if unknown:
            errors.append(f"Parameter '{p.id}': references unknown parameter/function {sorted(unknown)}.")
        dep_graph[p.id] = deps & seen_params

    # Cycle detection via Kahn's algorithm
    in_deg = {k: len(v) for k, v in dep_graph.items()}
    queue = [k for k, d in in_deg.items() if d == 0]
    visited = 0
    while queue:
        node = queue.pop()
        visited += 1
        for k, deps in dep_graph.items():
            if node in deps:
                in_deg[k] -= 1
                if in_deg[k] == 0:
                    queue.append(k)
    if visited < len(dep_graph):
        cyclic = sorted(k for k, d in in_deg.items() if d > 0)
        errors.append(f"Parameters: circular dependency detected among {cyclic}.")

    # 5. Reference prices
    price_ids: set[str] = set()
    for g_idx, grp in enumerate(cfg.reference_prices.groups, start=1):
        errors.extend(_validate_pdf(f"Price Group '{grp.id or g_idx}'", grp.pdf))
        for l_idx, lin in enumerate(grp.lines, start=1):
            if lin.id:
                if lin.id in price_ids:
                    errors.append(f"Reference Prices: duplicate Value ID '{lin.id}'.")
                price_ids.add(lin.id)
            errors.extend(_validate_pdf(f"Price Line '{lin.id or l_idx}'", lin.pdf))

    # 6. Event model
    outcome_ids: set[str] = set()
    for e_idx, ev in enumerate(cfg.events, start=1):
        if not ev.id.strip():
            errors.append(f"Event {e_idx}: Event ID cannot be empty.")
        for o_idx, out in enumerate(ev.outcomes, start=1):
            if not out.id.strip():
                errors.append(f"Event '{ev.id or e_idx}', Outcome {o_idx}: Outcome ID cannot be empty.")
                continue
            if out.id in outcome_ids:
                errors.append(f"Event Model: duplicate Outcome ID '{out.id}'.")
            outcome_ids.add(out.id)
            for s_idx, s_cfg in out.scenarios.items():
                errors.extend(
                    _validate_period_ranges(
                        f"Event '{ev.id}', Outcome '{out.id}', Scenario {s_idx}",
                        s_cfg.period_ranges,
                        s_cfg.outcome_weights,
                        allow_shorthand=True,
                    )
                )

    for ev in cfg.events:
        for dep in ev.depends_on:
            if dep and dep != "None" and dep not in outcome_ids:
                errors.append(f"Event '{ev.id}': depends on unknown outcome '{dep}'.")

    # 7. Quantity scenarios
    if not cfg.scenarios:
        errors.append("Quantity Scenarios: at least one scenario (Base Case) is required.")

    da = cfg.distribution_analysis
    valid_stks = set(da.stakeholders) if da.has_data() else set()
    valid_geos = set(da.geographies) if da.has_data() else set()

    for scn in cfg.scenarios:
        for g_idx, grp in enumerate(scn.groups, start=1):
            errors.extend(_validate_pdf(f"Scenario {scn.scenario_index}, Group '{grp.id or g_idx}'", grp.pdf))
            for l_idx, lin in enumerate(grp.lines, start=1):
                lbl = f"Scenario {scn.scenario_index}, Line '{lin.id or l_idx}'"
                if lin.value and price_ids and lin.value not in price_ids:
                    errors.append(f"{lbl}: references unknown Reference Price '{lin.value}'.")
                if lin.outcome_dependency and lin.outcome_dependency != "None" and lin.outcome_dependency not in outcome_ids:
                    errors.append(f"{lbl}: depends on unknown event outcome '{lin.outcome_dependency}'.")
                if da.has_data():
                    if lin.stakeholder_group and lin.stakeholder_group not in valid_stks:
                        errors.append(f"{lbl}: unknown stakeholder group '{lin.stakeholder_group}'.")
                    if lin.geographic_zone and lin.geographic_zone not in valid_geos:
                        errors.append(f"{lbl}: unknown geographic zone '{lin.geographic_zone}'.")
                errors.extend(_validate_period_ranges(lbl, lin.period_ranges, lin.quantities))
                errors.extend(_validate_pdf(lbl, lin.pdf))

    return errors
