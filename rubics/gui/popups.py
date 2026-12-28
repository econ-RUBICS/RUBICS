"""Modal popups for PDF settings, distributional weight matrices, and function/quantity plots."""

from __future__ import annotations

import FreeSimpleGUI as sg
import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from ..distribution_analysis import compute_income_weights
from ..distributions import pdf_mean_test
from ..expressions import build_interpolator, preview_quantity_stream
from ..models import CustomFunction, DistributionAnalysisSettings, PDFConfig


class PlotCanvas(FigureCanvasTkAgg):
    """Embed a Matplotlib Figure inside a FreeSimpleGUI/Tkinter Canvas element."""

    def __init__(self, figure: Figure, master) -> None:
        super().__init__(figure=figure, master=master)
        self.canvas = self.get_tk_widget()
        self.canvas.pack(side="top", fill="both", expand=1)


def format_pdf_summary(pdf: PDFConfig) -> str:
    """Format a compact multi-line summary of a PDFConfig for main-window display."""
    if not pdf.is_active():
        return ""
    fields = [
        ("Minimum", pdf.pdf_min),
        ("Maximum", pdf.pdf_max),
        ("Mean", pdf.pdf_mean),
        ("Sigma", pdf.pdf_stdev),
        ("Mode", pdf.pdf_mode),
        ("Median", pdf.pdf_median),
        ("Shape", pdf.pdf_shape),
        ("Scale", pdf.pdf_scale),
        ("Rate (lambda)", pdf.pdf_lambda),
        ("Custom x points", "\n".join(map(str, pdf.pdf_xs)) if pdf.pdf_xs else None),
        ("Custom y points", "\n".join(map(str, pdf.pdf_ys)) if pdf.pdf_ys else None),
        ("Rand each t", pdf.rand_each_t),
    ]
    lines = [f"{label}: {val}" for label, val in fields if val is not None and val != ""]
    return "\n".join(lines)


def open_pdf_settings_popup(parent_window: sg.Window, pdf_type: str, existing: PDFConfig | None = None) -> PDFConfig | None:
    """Open modal popup to configure parameters for the chosen PDF type.

    Returns an updated PDFConfig on Submit, PDFConfig(pdf_type='None') if 'None',
    or None if the user clicks Cancel.
    """
    if pdf_type == "None":
        return PDFConfig(pdf_type="None")

    prev = existing if (existing and existing.pdf_type == pdf_type) else PDFConfig(pdf_type=pdf_type)
    parent_window.disable()

    default_mean = "0.0" if pdf_type == "Log-normal" else "1.0"
    layout: list[list] = [[sg.Text(f"Selected Probability Distribution Function: {pdf_type}")]]

    if pdf_type in ("Uniform", "Bounded normal-like"):
        layout += [
            [sg.Text("PDF Minimum:"), sg.Input(str(prev.pdf_min if prev.pdf_min is not None else "0.9"), key="-MIN-", size=12, enable_events=True)],
            [sg.Text("PDF Maximum:"), sg.Input(str(prev.pdf_max if prev.pdf_max is not None else "1.1"), key="-MAX-", size=12, enable_events=True)],
        ]
    elif pdf_type in ("Triangular", "PERT"):
        layout += [
            [sg.Text("PDF Minimum:"), sg.Input(str(prev.pdf_min if prev.pdf_min is not None else "0.9"), key="-MIN-", size=12, enable_events=True)],
            [sg.Text("PDF Mode:"), sg.Input(str(prev.pdf_mode if prev.pdf_mode is not None else "1.0"), key="-MOD-", size=12, enable_events=True)],
            [sg.Text("PDF Maximum:"), sg.Input(str(prev.pdf_max if prev.pdf_max is not None else "1.1"), key="-MAX-", size=12, enable_events=True)],
        ]
    elif pdf_type in ("Folded normal", "Truncated normal", "Log-normal"):
        layout += [
            [sg.Text("PDF Mean:"), sg.Input(str(prev.pdf_mean if prev.pdf_mean is not None else default_mean), key="-MEA-", size=12, enable_events=True)],
            [sg.Text("PDF Sigma:"), sg.Input(str(prev.pdf_stdev if prev.pdf_stdev is not None else "0.02"), key="-SIG-", size=12, enable_events=True)],
        ]
    elif pdf_type == "Exponential":
        layout += [
            [sg.Text("PDF Rate (lambda):"), sg.Input(str(prev.pdf_lambda if prev.pdf_lambda is not None else "1.0"), key="-RAT-", size=12, enable_events=True)],
        ]
    elif pdf_type == "Log-logistic":
        layout += [
            [sg.Text("PDF Median:"), sg.Input(str(prev.pdf_median if prev.pdf_median is not None else "1.0"), key="-MED-", size=12, enable_events=True)],
            [sg.Text("PDF Shape:"), sg.Input(str(prev.pdf_shape if prev.pdf_shape is not None else "50.0"), key="-SHA-", size=12, enable_events=True)],
        ]
    elif pdf_type == "Custom Kinked PDF":
        xs_default = "\n".join(map(str, prev.pdf_xs)) if prev.pdf_xs else "0.8\n1.0\n1.2"
        ys_default = "\n".join(map(str, prev.pdf_ys)) if prev.pdf_ys else "0.0\n1.0\n0.0"
        layout += [
            [sg.Text("PDF Custom Xs:"), sg.Multiline(xs_default, key="-XS-", size=(12, 5), enable_events=True)],
            [sg.Text("PDF Custom Ys:"), sg.Multiline(ys_default, key="-YS-", size=(12, 5), enable_events=True)],
        ]

    layout += [
        [sg.Text("", key="-WARN-")],
        [sg.Checkbox("Randomise in each time period?", default=bool(prev.rand_each_t), key="-REACHT-")],
        [sg.Button("Submit"), sg.Button("Cancel")],
    ]

    popup = sg.Window("PDF Settings", layout, finalize=True, modal=True)

    def _build_cfg(vals: dict) -> PDFConfig:
        def _clean(k: str):
            v = vals.get(k)
            if v is None:
                return None
            try:
                return float(v)
            except ValueError:
                return str(v).strip()

        xs_raw = vals.get("-XS-")
        ys_raw = vals.get("-YS-")
        return PDFConfig(
            pdf_type=pdf_type,
            pdf_min=_clean("-MIN-"),
            pdf_max=_clean("-MAX-"),
            pdf_mode=_clean("-MOD-"),
            pdf_mean=_clean("-MEA-"),
            pdf_stdev=_clean("-SIG-"),
            pdf_lambda=_clean("-RAT-"),
            pdf_median=_clean("-MED-"),
            pdf_shape=_clean("-SHA-"),
            pdf_xs=[s.strip() for s in xs_raw.splitlines() if s.strip()] if xs_raw is not None else None,
            pdf_ys=[s.strip() for s in ys_raw.splitlines() if s.strip()] if ys_raw is not None else None,
            rand_each_t=bool(vals.get("-REACHT-", False)),
        )

    def _update_warning(cfg: PDFConfig) -> None:
        m = pdf_mean_test(cfg)
        if m == 1.0:
            popup["-WARN-"].update("The PDF Mean is 1.0")
        else:
            popup["-WARN-"].update(
                f"Warning: The PDF Mean is {m},\nplease ensure that the PDF is behaving as intended."
            )

    # Initial mean check
    _update_warning(_build_cfg(popup.read(timeout=0)[1] or {}))

    result: PDFConfig | None = None
    while True:
        ev, vals = popup.read()
        if ev in (sg.WIN_CLOSED, "Cancel"):
            break
        cfg = _build_cfg(vals)
        _update_warning(cfg)
        if ev == "Submit":
            result = cfg
            break

    popup.close()
    parent_window.enable()
    parent_window.bring_to_front()
    return result


def open_simple_weight_matrix_popup(
    parent_window: sg.Window,
    da: DistributionAnalysisSettings,
) -> DistributionAnalysisSettings | None:
    """Modal editor for direct distributional weights."""
    parent_window.disable()
    n_rows = len(da.stakeholders)
    n_cols = len(da.geographies)
    current = (
        da.weight_matrix
        if len(da.weight_matrix) == n_rows and all(len(r) == n_cols for r in da.weight_matrix)
        else [[1.0] * n_cols for _ in range(n_rows)]
    )

    col0 = [[sg.Text("Stakeholder \\ Zone")]] + [[sg.Text(stk)] for stk in da.stakeholders]
    cols_n = []
    for j, geo in enumerate(da.geographies):
        col = [[sg.Text(geo)]] + [
            [sg.Input(str(current[i][j]), key=f"-W_{i}_{j}-", size=10)] for i in range(n_rows)
        ]
        cols_n.append(sg.Column(col))

    layout = [
        [sg.Column(col0), *cols_n],
        [sg.Button("Submit"), sg.Button("Cancel")],
    ]
    win = sg.Window("Basic Weight Matrix", layout, modal=True, finalize=True)

    updated: DistributionAnalysisSettings | None = None
    while True:
        ev, vals = win.read()
        if ev in (sg.WIN_CLOSED, "Cancel"):
            break
        if ev == "Submit":
            new_mat = [
                [float(vals[f"-W_{i}_{j}-"]) for j in range(n_cols)] for i in range(n_rows)
            ]
            updated = DistributionAnalysisSettings(
                mode="simple",
                stakeholders=list(da.stakeholders),
                geographies=list(da.geographies),
                weight_matrix=new_mat,
                population_average_income=da.population_average_income,
                income_weighting_parameter=da.income_weighting_parameter,
                income_matrix=da.income_matrix,
            )
            break

    win.close()
    parent_window.enable()
    parent_window.bring_to_front()
    return updated


def open_income_weight_matrix_popup(
    parent_window: sg.Window,
    da: DistributionAnalysisSettings,
) -> DistributionAnalysisSettings | None:
    """Modal editor for isoelastic income-derived distributional weights."""
    parent_window.disable()
    n_rows = len(da.stakeholders)
    n_cols = len(da.geographies)
    inc_mat = (
        da.income_matrix
        if len(da.income_matrix) == n_rows and all(len(r) == n_cols for r in da.income_matrix)
        else [[1.0] * n_cols for _ in range(n_rows)]
    )

    col0 = [[sg.Text("Stakeholder \\ Zone")]] + [[sg.Text(stk)] for stk in da.stakeholders]
    cols_n = []
    for j, geo in enumerate(da.geographies):
        col = [[sg.Text(geo)]] + [
            [sg.Input(str(inc_mat[i][j]), key=f"-INC_{i}_{j}-", size=10, enable_events=True)]
            for i in range(n_rows)
        ]
        cols_n.append(sg.Column(col))

    def _render_weights(mat: list[list[float]]) -> str:
        df = pd.DataFrame(mat, columns=da.geographies)
        df.insert(0, "DA Table", da.stakeholders)
        return df.round(3).to_string(index=False)

    init_weights = compute_income_weights(
        inc_mat, da.population_average_income, da.income_weighting_parameter
    )

    layout = [
        [
            sg.Frame(
                "Income Weight Parameters",
                [
                    [
                        sg.Text("Population Average Income"),
                        sg.Input(str(da.population_average_income), key="-POP-", enable_events=True, size=12),
                    ],
                    [
                        sg.Text("Income Weighting Parameter (eta)"),
                        sg.Input(str(da.income_weighting_parameter), key="-ETA-", enable_events=True, size=12),
                    ],
                    [
                        sg.Text(
                            "0 = no income weighting; 1.0 = one-person-one-vote;\n"
                            ">1.0 = concave social welfare function favoring lower incomes."
                        )
                    ],
                ],
            )
        ],
        [sg.HorizontalSeparator()],
        [sg.Text("Subgroup Average Income")],
        [sg.Column(col0), *cols_n],
        [sg.HorizontalSeparator()],
        [sg.Text("Computed Weights")],
        [
            sg.Text(
                _render_weights(init_weights),
                key="-WEIGHT_PREVIEW-",
                font=("Courier New", 10),
                relief="groove",
                border_width=1,
            )
        ],
        [sg.Button("Submit"), sg.Button("Cancel")],
    ]

    win = sg.Window("Income Weight Matrix", layout, modal=True, finalize=True)
    updated: DistributionAnalysisSettings | None = None

    while True:
        ev, vals = win.read()
        if ev in (sg.WIN_CLOSED, "Cancel"):
            break

        try:
            pop = float(vals["-POP-"])
            eta = float(vals["-ETA-"])
            cur_inc = [[float(vals[f"-INC_{i}_{j}-"]) for j in range(n_cols)] for i in range(n_rows)]
            cur_w = compute_income_weights(cur_inc, pop, eta)
            win["-WEIGHT_PREVIEW-"].update(_render_weights(cur_w))
        except (ValueError, TypeError):
            cur_inc = inc_mat
            cur_w = init_weights

        if ev == "Submit":
            updated = DistributionAnalysisSettings(
                mode="income",
                stakeholders=list(da.stakeholders),
                geographies=list(da.geographies),
                weight_matrix=cur_w,
                population_average_income=float(vals["-POP-"]),
                income_weighting_parameter=float(vals["-ETA-"]),
                income_matrix=cur_inc,
            )
            break

    win.close()
    parent_window.enable()
    parent_window.bring_to_front()
    return updated


def open_function_plot_popup(parent_window: sg.Window, func_cfg: CustomFunction) -> None:
    """Plot a preview of an interpolated 1D CustomFunction."""
    parent_window.disable()
    try:
        interper = build_interpolator(func_cfg)
        xs = np.asarray(func_cfg.x_values, dtype=float)
        ys = np.asarray(func_cfg.y_values, dtype=float)

        layout = [
            [sg.Frame("", [[sg.Canvas(key="-CANVAS-", expand_x=True, expand_y=True)]], size=(640, 480))],
            [sg.Button("Close")],
        ]
        win = sg.Window(f"Interpolation: {func_cfg.id}", layout, finalize=True, resizable=True, modal=True)
        fig = Figure(figsize=(5, 4), dpi=100)
        ax = fig.add_subplot()
        canvas = PlotCanvas(fig, win["-CANVAS-"].Widget)

        ax.set_title(f"Interpolation Function ({func_cfg.interpolation_method})")
        ax.set_xlabel("X values")
        ax.set_ylabel("Y values")
        ax.plot(xs, ys, "ok", ms=5)
        x_line = np.linspace(float(np.min(xs)), float(np.max(xs)), 1000)
        ax.plot(x_line, interper(x_line), "saddlebrown", lw=2.5)
        canvas.draw()

        while True:
            ev, _ = win.read()
            if ev in (sg.WIN_CLOSED, "Close"):
                break
        win.close()
    except Exception as exc:
        sg.popup_error(f"Could not plot function:\n{exc}")
    finally:
        parent_window.enable()
        parent_window.bring_to_front()


def open_quantity_plot_popup(
    parent_window: sg.Window,
    period_ranges: list[str],
    expressions: list[str],
    title: str = "Quantity Stream",
    ylabel: str = "Quantity",
) -> None:
    """Plot a deterministic preview of a quantity or probability stream over time."""
    parent_window.disable()
    try:
        periods, vals = preview_quantity_stream(period_ranges, expressions)
        layout = [
            [sg.Frame("", [[sg.Canvas(key="-CANVAS-", expand_x=True, expand_y=True)]], size=(640, 480))],
            [sg.Button("Close")],
        ]
        win = sg.Window(title, layout, finalize=True, resizable=True, modal=True)
        fig = Figure(figsize=(5, 4), dpi=100)
        ax = fig.add_subplot()
        canvas = PlotCanvas(fig, win["-CANVAS-"].Widget)

        ax.set_title(title)
        ax.set_xlabel("Period")
        ax.set_ylabel(ylabel)
        ax.plot(periods, vals)
        canvas.draw()

        while True:
            ev, _ = win.read()
            if ev in (sg.WIN_CLOSED, "Close"):
                break
        win.close()
    except Exception as exc:
        sg.popup_error(f"Could not plot stream (note: preview only supports numeric/t expressions):\n{exc}")
    finally:
        parent_window.enable()
        parent_window.bring_to_front()
