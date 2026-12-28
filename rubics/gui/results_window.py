"""Interactive FreeSimpleGUI Results Window for a single SimulationRun."""

from __future__ import annotations

import re

import FreeSimpleGUI as sg
from matplotlib.figure import Figure

from ..io_settings import dumps_json
from ..results import (
    ResultsOptions,
    compute_results_table,
    compute_scenario_npv,
    export_simulations_csv,
    render_histo_cdf,
)
from ..sensitivity import (
    LINE_ITEM_METRICS,
    MODEL_INPUT_METRICS,
    SensitivityResult,
    compute_input_sensitivity,
    compute_line_item_sensitivity,
    export_sensitivity_csv,
    format_sensitivity_table,
    render_scatter_plot,
    render_tornado_chart,
)
from ..simulation import SimulationRun
from .popups import PlotCanvas


MEASURE_CHOICES = [
    "Average",
    "P5",
    "P10",
    "P20",
    "P30",
    "P40",
    "P50",
    "P60",
    "P70",
    "P80",
    "P90",
    "P95",
]


class ResultsWindow:
    """Manages one interactive results window (summary table, NPV plot, sensitivity, JSON readout)."""

    def __init__(self, run_number: int, sim_run: SimulationRun) -> None:
        self.run_number = run_number
        self.sim_run = sim_run
        self.options = ResultsOptions()
        self.closed = False
        self.current_sensitivity: SensitivityResult | None = None

        cost_groups = list(
            dict.fromkeys(
                sim_run.quantity_stream_table.loc[
                    sim_run.quantity_stream_table["type"] == "Costs", "group_id"
                ].tolist()
            )
        )
        bcr_choices = ["All"] + [g for g in cost_groups if g]

        da = sim_run.config.distribution_analysis
        if da.has_data():
            col0 = [[sg.Text("Stakeholder \\ Zone")]] + [[sg.Text(s)] for s in da.stakeholders]
            cols_n = []
            for j, geo in enumerate(da.geographies):
                col = [[sg.Text(geo)]] + [
                    [
                        sg.Checkbox(
                            "",
                            default=True,
                            key=f"-DA_{i}_{j}-",
                            enable_events=True,
                        )
                    ]
                    for i in range(len(da.stakeholders))
                ]
                cols_n.append(sg.Column(col))

            da_frame = sg.Frame(
                "Distribution Analysis",
                [
                    [
                        sg.Text("Display"),
                        sg.Combo(
                            ["Unweighted", "Weighted"],
                            default_value="Unweighted",
                            key="-WEIGHT_USE-",
                            enable_events=True,
                            readonly=True,
                        ),
                        sg.Text("results"),
                    ],
                    [sg.Column(col0), *cols_n],
                ],
                vertical_alignment="top",
            )
        else:
            da_frame = sg.Text("")

        _, table_text, ml_height, ml_width, _ = compute_results_table(sim_run, self.options)
        scn_choices = sim_run.scenario_indices
        default_scn = scn_choices[0] if scn_choices else 0

        results_tab = [
            [
                sg.Frame(
                    "Initialisation",
                    [
                        [sg.Text(f"Date/Time: {sim_run.timestamp.strftime('%Y-%m-%d %H:%M:%S')}")],
                        [sg.Text(f"Number of Simulations: {sim_run.n_simulations}")],
                        [sg.Text(f"Number of Periods: {sim_run.n_periods}")],
                        [
                            sg.Text("Scenarios 1+ net of Scenario 0?"),
                            sg.Combo(["Yes", "No"], default_value="No", key="-NET_SCN0-", enable_events=True, readonly=True),
                        ],
                        [
                            sg.Text("Monte Carlo Results to Display:"),
                            sg.Combo(MEASURE_CHOICES, default_value="Average", key="-MEASURE-", enable_events=True, readonly=True),
                        ],
                        [
                            sg.Text("BCR Denominator:"),
                            sg.Combo(bcr_choices, default_value="All", key="-BCR_DENOM-", enable_events=True, readonly=True),
                        ],
                    ],
                    vertical_alignment="top",
                ),
                da_frame,
            ],
            [
                sg.Frame(
                    "CBA RESULTS",
                    [
                        [
                            sg.Multiline(
                                default_text=table_text,
                                key="-TABLE-",
                                font=("Courier New", 10),
                                write_only=True,
                                size=(min(ml_width + 2, 110), min(ml_height + 1, 35)),
                            )
                        ],
                        [sg.Button("Export Simulation Data", key="-EXPORT_SIMS-")],
                    ],
                    vertical_alignment="top",
                ),
                sg.Frame(
                    "",
                    [
                        [
                            sg.Text("Scenario to graph:"),
                            sg.Combo(
                                scn_choices,
                                default_value=default_scn,
                                key="-SCN_GRAPH-",
                                enable_events=True,
                                readonly=True,
                            ),
                        ],
                        [sg.Canvas(key="-GRAPH-", expand_x=True, expand_y=True)],
                        [sg.Button("Save Graph", key="-SAVE_GRAPH-")],
                    ],
                    size=(640, 480),
                    vertical_alignment="top",
                ),
            ],
        ]

        sensitivity_tab = [
            [
                sg.Frame(
                    "Sensitivity Controls (Target: Scenario NPV)",
                    [
                        [
                            sg.Text("Scenario:"),
                            sg.Combo(
                                scn_choices,
                                default_value=default_scn,
                                key="-SENS_SCN-",
                                enable_events=True,
                                readonly=True,
                                size=(6, 1),
                            ),
                            sg.Text("Analysis Level:"),
                            sg.Combo(
                                ["Line Items", "Model Inputs"],
                                default_value="Line Items",
                                key="-SENS_LEVEL-",
                                enable_events=True,
                                readonly=True,
                                size=(14, 1),
                            ),
                            sg.Text("Chart Type:"),
                            sg.Combo(
                                ["Tornado Chart", "Scatter Plot"],
                                default_value="Tornado Chart",
                                key="-SENS_CHART-",
                                enable_events=True,
                                readonly=True,
                                size=(14, 1),
                            ),
                            sg.Text("Tornado Metric:"),
                            sg.Combo(
                                LINE_ITEM_METRICS,
                                default_value=LINE_ITEM_METRICS[0],
                                key="-SENS_METRIC-",
                                enable_events=True,
                                readonly=True,
                                size=(26, 1),
                            ),
                        ],
                        [
                            sg.Text("Scatter Input:"),
                            sg.Combo(
                                [],
                                default_value="",
                                key="-SENS_SCATTER_ITEM-",
                                enable_events=True,
                                readonly=True,
                                size=(42, 1),
                            ),
                            sg.Text("Top N:"),
                            sg.Combo(
                                [5, 10, 12, 15, 20],
                                default_value=12,
                                key="-SENS_TOPN-",
                                enable_events=True,
                                readonly=True,
                                size=(5, 1),
                            ),
                            sg.Text("(Respects Net of Scn 0 & Distribution filters from CBA Results tab)", font=("Arial", 8, "italic")),
                        ],
                    ],
                    expand_x=True,
                )
            ],
            [
                sg.Frame(
                    "Sensitivity Table",
                    [
                        [
                            sg.Multiline(
                                default_text="",
                                key="-SENS_TABLE-",
                                font=("Courier New", 9),
                                write_only=True,
                                size=(88, 28),
                            )
                        ],
                        [sg.Button("Export Sensitivity CSV", key="-EXPORT_SENS-")],
                    ],
                    vertical_alignment="top",
                ),
                sg.Frame(
                    "Sensitivity Chart",
                    [
                        [sg.Canvas(key="-SENS_GRAPH-", expand_x=True, expand_y=True)],
                        [sg.Button("Save Sensitivity Graph", key="-SAVE_SENS_GRAPH-")],
                    ],
                    size=(640, 480),
                    vertical_alignment="top",
                ),
            ],
        ]

        settings_json_str = dumps_json(sim_run.config)
        settings_tab = [
            [sg.Multiline(default_text=settings_json_str, key="-SETTINGS_JSON-", size=(85, 40), disabled=True)],
            [sg.Button("Save Settings as .json", key="-SAVE_SETS-")],
        ]

        layout = [
            [
                sg.TabGroup(
                    [
                        [
                            sg.Tab("CBA Results", results_tab),
                            sg.Tab("Sensitivity Analysis", sensitivity_tab),
                            sg.Tab("Settings Readout", settings_tab),
                        ]
                    ]
                )
            ]
        ]

        self.window = sg.Window(
            f"CBA Results #{run_number}",
            layout,
            finalize=True,
            resizable=True,
            enable_close_attempted_event=True,
        )

        self.fig = Figure(figsize=(5, 4), dpi=100)
        self.ax_hist = self.fig.add_subplot()
        self.ax_cdf = self.ax_hist.twinx()
        self.canvas = PlotCanvas(self.fig, self.window["-GRAPH-"].Widget)
        self._refresh_plot(default_scn)

        self.sens_fig = Figure(figsize=(5.5, 4.2), dpi=100)
        self.sens_ax = self.sens_fig.add_subplot()
        self.sens_canvas = PlotCanvas(self.sens_fig, self.window["-SENS_GRAPH-"].Widget)
        self._refresh_sensitivity(
            scenario=default_scn,
            level="Line Items",
            chart_type="Tornado Chart",
            metric=LINE_ITEM_METRICS[0],
            scatter_item="",
            top_n=12,
        )

    def _refresh_plot(self, scenario: int) -> None:
        npv_vals = compute_scenario_npv(self.sim_run, scenario, self.options)
        render_histo_cdf(self.ax_hist, self.ax_cdf, npv_vals, scenario)
        self.canvas.draw()

    def _refresh_sensitivity(
        self,
        scenario: int,
        level: str,
        chart_type: str,
        metric: str,
        scatter_item: str,
        top_n: int,
    ) -> None:
        if level == "Line Items":
            res = compute_line_item_sensitivity(self.sim_run, scenario, self.options)
            valid_metrics = LINE_ITEM_METRICS
        else:
            res = compute_input_sensitivity(self.sim_run, scenario, self.options)
            valid_metrics = MODEL_INPUT_METRICS

        self.current_sensitivity = res
        self.window["-SENS_TABLE-"].update(format_sensitivity_table(res))

        if metric not in valid_metrics:
            metric = valid_metrics[0]
        self.window["-SENS_METRIC-"].update(values=valid_metrics, value=metric)

        items = list(res.input_series.keys())
        chosen_item = scatter_item if scatter_item in items else (items[0] if items else "")
        self.window["-SENS_SCATTER_ITEM-"].update(values=items, value=chosen_item)

        if chart_type == "Scatter Plot":
            render_scatter_plot(self.sens_ax, res, chosen_item)
        else:
            render_tornado_chart(self.sens_ax, res, metric=metric, top_n=top_n)
        self.sens_canvas.draw()

    def poll(self) -> None:
        """Non-blocking poll of window events; call from main event loop."""
        if self.closed:
            return
        event, vals = self.window.read(timeout=20)
        if event == "__TIMEOUT__":
            return
        if event in (sg.WINDOW_CLOSE_ATTEMPTED_EVENT, sg.WIN_CLOSED):
            self.window.close()
            self.closed = True
            return

        if event == "-SAVE_GRAPH-":
            path = sg.popup_get_file(
                "Save graph as:",
                save_as=True,
                file_types=(
                    ("PNG", "*.png"),
                    ("PDF", "*.pdf"),
                    ("SVG", "*.svg"),
                    ("JPEG", "*.jpg"),
                ),
            )
            if path:
                try:
                    self.fig.savefig(path, dpi=600)
                except Exception as exc:
                    sg.popup_error(f"Could not save graph:\n{exc}")
            return

        if event == "-SAVE_SENS_GRAPH-":
            path = sg.popup_get_file(
                "Save sensitivity graph as:",
                save_as=True,
                file_types=(
                    ("PNG", "*.png"),
                    ("PDF", "*.pdf"),
                    ("SVG", "*.svg"),
                    ("JPEG", "*.jpg"),
                ),
            )
            if path:
                try:
                    self.sens_fig.savefig(path, dpi=600)
                except Exception as exc:
                    sg.popup_error(f"Could not save sensitivity graph:\n{exc}")
            return

        if event == "-EXPORT_SENS-":
            if self.current_sensitivity is None or self.current_sensitivity.table.empty:
                sg.popup_quick_message("No sensitivity table to export.")
                return
            path = sg.popup_get_file(
                "Export sensitivity CSV as:",
                save_as=True,
                default_extension=".csv",
                file_types=(("CSV", "*.csv"),),
            )
            if path:
                try:
                    export_sensitivity_csv(self.current_sensitivity, path)
                except Exception as exc:
                    sg.popup_error(f"Could not export sensitivity CSV:\n{exc}")
            return

        if event == "-SAVE_SETS-":
            path = sg.popup_get_file("Save settings as:", save_as=True, file_types=(("JSON", "*.json"),))
            if path:
                try:
                    with open(path, "w", encoding="utf-8") as f:
                        f.write(vals["-SETTINGS_JSON-"])
                except Exception as exc:
                    sg.popup_error(f"Could not save settings:\n{exc}")
            return

        if event == "-EXPORT_SIMS-":
            path = sg.popup_get_file(
                "Export simulation CSV as:",
                save_as=True,
                default_extension=".csv",
                file_types=(("CSV", "*.csv"),),
            )
            if path:
                try:
                    export_simulations_csv(self.sim_run, path)
                except Exception as exc:
                    sg.popup_error(f"Could not export CSV:\n{exc}")
            return

        if event in ("-MEASURE-", "-WEIGHT_USE-", "-NET_SCN0-", "-SCN_GRAPH-", "-BCR_DENOM-") or (
            isinstance(event, str) and re.match(r"-DA_\d+_\d+-", event)
        ):
            self.options.measure = vals["-MEASURE-"]
            self.options.net_of_scenario_0 = vals["-NET_SCN0-"]
            self.options.bcr_denominator = vals["-BCR_DENOM-"]

            da = self.sim_run.config.distribution_analysis
            if da.has_data():
                self.options.use_weights = vals["-WEIGHT_USE-"]
                segs = []
                for i, stk in enumerate(da.stakeholders):
                    for j, geo in enumerate(da.geographies):
                        if vals.get(f"-DA_{i}_{j}-", False):
                            segs.append((stk, geo))
                self.options.distribution_segments = segs
            else:
                self.options.distribution_segments = None

            _, table_text, _, _, fell_back = compute_results_table(self.sim_run, self.options)
            if fell_back:
                self.options.bcr_denominator = "All"
                self.window["-BCR_DENOM-"].update(value="All")
            self.window["-TABLE-"].update(table_text)
            self._refresh_plot(int(vals["-SCN_GRAPH-"]))
            self._refresh_sensitivity(
                scenario=int(vals["-SENS_SCN-"]),
                level=vals["-SENS_LEVEL-"],
                chart_type=vals["-SENS_CHART-"],
                metric=vals["-SENS_METRIC-"],
                scatter_item=vals["-SENS_SCATTER_ITEM-"],
                top_n=int(vals["-SENS_TOPN-"]),
            )
            return

        if event in (
            "-SENS_SCN-",
            "-SENS_LEVEL-",
            "-SENS_CHART-",
            "-SENS_METRIC-",
            "-SENS_SCATTER_ITEM-",
            "-SENS_TOPN-",
        ):
            self._refresh_sensitivity(
                scenario=int(vals["-SENS_SCN-"]),
                level=vals["-SENS_LEVEL-"],
                chart_type=vals["-SENS_CHART-"],
                metric=vals["-SENS_METRIC-"],
                scatter_item=vals["-SENS_SCATTER_ITEM-"],
                top_n=int(vals["-SENS_TOPN-"]),
            )
