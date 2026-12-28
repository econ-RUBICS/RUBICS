"""Main FreeSimpleGUI application controller for RUBICS v2."""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import FreeSimpleGUI as sg
import numpy as np

from ..distribution_analysis import format_weight_table
from ..io_settings import load_json, load_xlsx, save_json
from ..macro_data import MacroDataStore
from ..models import (
    CBAConfig,
    CURRENCY_MEASURES,
    CURRENCY_RANGES,
    CustomFunction,
    DISCOUNTING_METHODS,
    DiscountRateSettings,
    DistributionAnalysisSettings,
    INTERPOLATION_METHODS,
    ModelEvent,
    MonteCarloSettings,
    PDFConfig,
    PDF_TYPES,
    Parameter,
    PriceGroup,
    PriceLine,
    QuantityGroup,
    QuantityLine,
    QuantityScenario,
    ReferencePriceSettings,
)
from ..simulation import run_simulation
from ..validation import validate_config
from .event_builder import open_event_model_builder
from .popups import (
    format_pdf_summary,
    open_function_plot_popup,
    open_income_weight_matrix_popup,
    open_pdf_settings_popup,
    open_quantity_plot_popup,
    open_simple_weight_matrix_popup,
)
from .results_window import ResultsWindow


def _find_icon(data_dir: Path) -> str | None:
    for candidate in (data_dir / "RUBICS ICON.ico", data_dir.parent / "RUBICS ICON.ico"):
        if candidate.exists():
            return str(candidate)
    return None


class RubicsApp:
    """Main desktop GUI controller for RUBICS v2."""

    def __init__(self, data_dir: str | Path | None = None) -> None:
        self.macro = MacroDataStore(data_dir)
        self.current_year = dt.date.today().year

        # Structured state that supplements widget values
        self.pdf_store: dict[str, PDFConfig] = {}  # key_prefix -> PDFConfig
        self.da_settings = DistributionAnalysisSettings()
        self.events: list[ModelEvent] = []
        self.n_functions = 0
        self.n_params = 0
        self.pr_groups: dict[int, int] = {}  # grp_idx -> line_count
        self.n_scenarios = 0
        self.qs_groups: dict[int, int] = {}  # grp_idx -> line_count

        # Cached real-adjusted prices by PriceLine ID: line_id -> (rav_display, units)
        self.price_lookup: dict[str, tuple[str, str]] = {}

        self.run_counter = 0
        self.result_windows: list[ResultsWindow] = []

        self.window = self._build_main_window()
        self._init_default_rows()

    def _reset_window(self) -> None:
        """Close and rebuild the main window with a clean model state."""
        self.window.close()
        self.pdf_store = {}
        self.da_settings = DistributionAnalysisSettings()
        self.events = []
        self.n_functions = 0
        self.n_params = 0
        self.pr_groups = {}
        self.n_scenarios = 0
        self.qs_groups = {}
        self.price_lookup = {}
        self.window = self._build_main_window()
        self._init_default_rows()

    def _build_main_window(self) -> sg.Window:
        cpi_val, cpi_yr = self.macro.cpi_numerator("AUS", self.current_year)
        exchr_home = self.macro.exchange_rate("AUS", self.current_year, "5 years", "Median")

        menu_def = [
            ["&File", ["&New", "&Load Settings", ["&From .json", "&From .xlsx"], "&Save Settings"]],
            ["&Presets", ["&Update CPI from WorldBank", "&Update Exchange Rates from WorldBank"]],
        ]

        dr_tab = [
            [sg.Menu(menu_def)],
            [
                sg.Text("Discounting method"),
                sg.Combo(DISCOUNTING_METHODS, default_value="Constant", key="-DR_TYPE-", enable_events=True, readonly=True),
                sg.VerticalSeparator(),
                sg.Column(
                    [
                        [sg.pin(sg.Text("Discount Rate (%):", key="-DR_MAINTXT-")), sg.pin(sg.Input("0.0", key="-DR_MAIN-", size=10))],
                        [sg.pin(sg.Text("Discount Std. Dev:", key="-DR_SIGTXT-", visible=False)), sg.pin(sg.Input("", key="-DR_SIG-", size=10, visible=False))],
                    ]
                ),
                sg.Column(
                    [
                        [sg.pin(sg.Text("Step Range:", key="-DR_STEP_RANGETXT-", visible=False))],
                        [sg.pin(sg.Multiline("", key="-DR_STEP_RANGE-", size=(10, 4), visible=False))],
                    ]
                ),
                sg.Column(
                    [
                        [sg.pin(sg.Text("Discount Rate (%):", key="-DR_STEP_RATETXT-", visible=False))],
                        [sg.pin(sg.Multiline("", key="-DR_STEP_RATE-", size=(10, 4), visible=False))],
                    ]
                ),
                sg.Column(
                    [
                        [sg.pin(sg.Text("All periods thereafter:", key="-DR_STEP_BASETXT-", visible=False))],
                        [sg.pin(sg.Input("0.0", key="-DR_STEP_BASE-", size=10, visible=False))],
                    ]
                ),
            ],
            [
                sg.Text("Probability\nDistribution\nFunction:"),
                sg.Combo(PDF_TYPES, default_value="None", key="-DR_MC_TYPE-", enable_events=True, size=18, readonly=True),
                sg.pin(sg.Text("PDF settings:", key="-DR_PDFSETTXT-", visible=False)),
                sg.pin(sg.Text("", key="-DR_PDFSET-", relief="groove", border_width=1, visible=False)),
            ],
            [sg.Text("Comments/\nMetadata:"), sg.Multiline("", key="-DR_CM-", size=(45, 4))],
        ]

        da_tab = [
            [sg.Frame("", [[sg.Text("List Stakeholder Groups (one per line)")], [sg.Multiline("", size=(25, 4), key="-DA_STKGRP-", enable_events=True)]])],
            [sg.Frame("", [[sg.Text("List Geographic Zones (one per line)")], [sg.Multiline("", size=(25, 4), key="-DA_GEOGRP-", enable_events=True)]])],
            [sg.HorizontalSeparator()],
            [sg.Text("Weight Matrix")],
            [sg.pin(sg.Text("", key="-DA_TABLE_DISPLAY-", visible=False, font=("Courier New", 10), relief="groove", border_width=1))],
            [
                sg.Button("Input Basic Weights", key="-DA_BASIC-", disabled=True),
                sg.Button("Input Income Weights", key="-DA_INCOME-", disabled=True),
            ],
        ]

        fnc_tab = [
            [sg.Text("Interpolate a continuous 1D function from discrete (x, y) data points.")],
            [sg.Button("Add Function", key="-ADD_FUNCTION-")],
            [
                sg.Column(
                    [[sg.Frame("Functions", [[]], key="-FUNCTIONS-")]],
                    key="-FNC_COLS-",
                    size=(1350, 480),
                    scrollable=True,
                    vertical_scroll_only=True,
                )
            ],
        ]

        par_tab = [
            [sg.Button("Add Parameter", key="-ADD_PARAM-")],
            [
                sg.Column(
                    [[sg.Frame("Parameters", [[]], key="-PARAMETERS-")]],
                    key="-PAR_COLS-",
                    size=(1350, 480),
                    scrollable=True,
                    vertical_scroll_only=True,
                )
            ],
        ]

        pr_tab = [
            [
                sg.Frame(
                    "Analysis Settings",
                    [
                        [
                            sg.Text("Select Country"),
                            sg.Combo(self.macro.country_names, default_value="Australia", key="-PR_COUNTRY-", enable_events=True, readonly=True),
                            sg.Text("Year of Analysis"),
                            sg.Combo(list(range(self.current_year, 1999, -1)), default_value=self.current_year, key="-PR_YEAR-", enable_events=True, readonly=True),
                        ],
                        [
                            sg.Text(
                                f"CPI conversion numerator: {np.around(cpi_val, 3)} (year {cpi_yr})",
                                key="-CPI_NUMRTXT-",
                            )
                        ],
                        [
                            sg.Text("Currency Conversion Range:"),
                            sg.Combo(CURRENCY_RANGES, default_value="5 years", key="-PR_CUR_RANGE-", enable_events=True, readonly=True),
                            sg.Text("Measure:"),
                            sg.Combo(CURRENCY_MEASURES, default_value="Median", key="-PR_CUR_POINT-", enable_events=True, readonly=True),
                        ],
                        [
                            sg.Text(
                                f"Benchmark exchange rate: AUS {np.around(exchr_home, 3)}/USD",
                                key="-EXCHR_TXT-",
                            )
                        ],
                    ],
                )
            ],
            [sg.Button("Add New Group", key="-ADD_PRICE_GROUP-")],
            [
                sg.Column(
                    [[sg.Frame("", [[]], key="-PRICE_GROUPS-")]],
                    key="-PG_COLS-",
                    size=(1350, 420),
                    scrollable=True,
                    vertical_scroll_only=True,
                )
            ],
        ]

        qnt_tab = [
            [sg.Button("Add Scenario", key="-ADD_SCENARIO-"), sg.Button("Event Model Builder", key="-EVENT_BUILDER-")],
            [
                sg.Column(
                    [[sg.TabGroup([[]], key="-QNT_TABGROUP-")]],
                    key="-QS_COLS-",
                    size=(1350, 520),
                    scrollable=True,
                    vertical_scroll_only=True,
                )
            ],
        ]

        res_tab = [
            [sg.Text("Set Seed:"), sg.Input(dt.datetime.now().strftime("%f"), key="-RES_SET_SEED-", size=12)],
            [sg.Text("Number of Simulations:"), sg.Input("50000", key="-RES_NUM_SIMS-", size=12)],
            [sg.Button("Run Monte Carlo Analysis", key="-RES_RUN-")],
        ]

        layout = [
            [
                sg.TabGroup(
                    [
                        [
                            sg.Tab("Discount Rate", dr_tab),
                            sg.Tab("Distribution Analysis", da_tab),
                            sg.Tab("Functions", fnc_tab),
                            sg.Tab("Parameters", par_tab),
                            sg.Tab("Reference Prices", pr_tab),
                            sg.Tab("Quantity Scenarios", qnt_tab),
                            sg.Tab("Results", res_tab),
                        ]
                    ]
                )
            ]
        ]

        return sg.Window(
            "RUBICS v2",
            layout,
            finalize=True,
            resizable=True,
            font=("Helvetica", 10),
            icon=_find_icon(self.macro.data_dir),
        )

    def _init_default_rows(self) -> None:
        self._add_price_group()
        self._add_price_line(1, "Australia", self.current_year)
        self.qs_groups = {1: 1}
        self._add_scenario_tab()
        self.window["-QNT_SCENARIO_0-"].update("Base Case")
        self._add_scenario_tab()

    # ------------------------------------------------------------------
    # Dynamic layout builders
    # ------------------------------------------------------------------
    def _add_function_row(self) -> int:
        self.n_functions += 1
        idx = self.n_functions
        self.window.extend_layout(
            self.window["-FUNCTIONS-"],
            [
                [
                    sg.Frame(
                        f"Function {idx}",
                        [
                            [
                                sg.Column([[sg.Text("Function ID:")], [sg.Input("", key=f"-FNC{idx}_ID-", size=12)]]),
                                sg.VerticalSeparator(),
                                sg.Column([[sg.Text("x values:")], [sg.Multiline("", key=f"-FNC{idx}_XVALS-", size=(10, 4))]]),
                                sg.Column([[sg.Text("y values:")], [sg.Multiline("", key=f"-FNC{idx}_YVALS-", size=(10, 4))]]),
                                sg.VerticalSeparator(),
                                sg.Column(
                                    [
                                        [sg.Text("Interpolation:")],
                                        [sg.Combo(INTERPOLATION_METHODS, default_value="Linear", key=f"-FNC{idx}_INTERP-", enable_events=True, size=18, readonly=True)],
                                        [sg.pin(sg.Text("Smoothing (0-1):", key=f"-FNC{idx}_SMOOTHTXT-", visible=False))],
                                        [sg.pin(sg.Input("0.0", key=f"-FNC{idx}_SMOOTHSET-", size=10, visible=False))],
                                    ]
                                ),
                                sg.Button("Plot", key=f"-FNC{idx}_GRAPH-"),
                                sg.VerticalSeparator(),
                                sg.Column([[sg.Text("Comments:")], [sg.Multiline("", key=f"-FNC{idx}_CM-", size=(35, 4))]]),
                            ]
                        ],
                    )
                ]
            ],
        )
        self.window.refresh()
        self.window["-FNC_COLS-"].contents_changed()
        return idx

    def _add_parameter_row(self) -> int:
        self.n_params += 1
        idx = self.n_params
        self.window.extend_layout(
            self.window["-PARAMETERS-"],
            [
                [
                    sg.Frame(
                        f"Parameter {idx}",
                        [
                            [
                                sg.Column([[sg.Text("Parameter ID:")], [sg.Input("", key=f"-PAR{idx}_ID-", size=12)]]),
                                sg.VerticalSeparator(),
                                sg.Column([[sg.Text("Period range:")], [sg.Multiline("", key=f"-PAR{idx}_PRANGE-", size=(10, 4))]]),
                                sg.Column([[sg.Text("Value:")], [sg.Multiline("", key=f"-PAR{idx}_PVALUE-", size=(14, 4))]]),
                                sg.VerticalSeparator(),
                                sg.Column(
                                    [
                                        [sg.Text("PDF:")],
                                        [sg.Combo(PDF_TYPES, default_value="None", key=f"-PAR{idx}_MC_TYPE-", enable_events=True, size=16, readonly=True)],
                                    ]
                                ),
                                sg.Column(
                                    [
                                        [sg.pin(sg.Text("PDF settings:", key=f"-PAR{idx}_PDFSETTXT-", visible=False))],
                                        [sg.pin(sg.Text("", key=f"-PAR{idx}_PDFSET-", relief="groove", border_width=1, visible=False))],
                                    ]
                                ),
                                sg.VerticalSeparator(),
                                sg.Column([[sg.Text("Comments:")], [sg.Multiline("", key=f"-PAR{idx}_CM-", size=(35, 4))]]),
                            ]
                        ],
                    )
                ]
            ],
        )
        self.window.refresh()
        self.window["-PAR_COLS-"].contents_changed()
        return idx

    def _add_price_group(self) -> int:
        grp = len(self.pr_groups) + 1
        self.pr_groups[grp] = 0
        self.window.extend_layout(
            self.window["-PRICE_GROUPS-"],
            [
                [
                    sg.Frame(
                        f"Price Group {grp}",
                        [
                            [sg.Text("Group ID:"), sg.Input("", key=f"-PG{grp}_ID-", size=16)],
                            [
                                sg.Text("PDF:"),
                                sg.Combo(PDF_TYPES, default_value="None", key=f"-PG{grp}_MC_TYPE-", enable_events=True, size=16, readonly=True),
                                sg.pin(sg.Text("PDF settings:", key=f"-PG{grp}_PDFSETTXT-", visible=False)),
                                sg.pin(sg.Text("", key=f"-PG{grp}_PDFSET-", relief="groove", border_width=1, visible=False)),
                            ],
                            [sg.Button("Add Price Line", key=f"-ADD_TO_PG_{grp}-")],
                        ],
                        key=f"-PRICE_GROUP_{grp}-",
                    )
                ]
            ],
        )
        self.window.refresh()
        self.window["-PG_COLS-"].contents_changed()
        return grp

    def _add_price_line(self, grp: int, country: str, year: int) -> int:
        self.pr_groups[grp] += 1
        lin = self.pr_groups[grp]
        iso3 = self.macro.country_to_iso3(country) if country in self.macro.country_names else "AUS"
        self.window.extend_layout(
            self.window[f"-PRICE_GROUP_{grp}-"],
            [
                [
                    sg.Frame(
                        f"Group {grp}, Item {lin}",
                        [
                            [
                                sg.Column([[sg.Text("Value ID:")], [sg.Input("", key=f"-PG{grp}_LIN{lin}_ID-", size=14, enable_events=True)]]),
                                sg.Column([[sg.Text("Units:")], [sg.Input("", key=f"-PG{grp}_LIN{lin}_UN-", size=10, enable_events=True)]]),
                                sg.Column([[sg.Text("Nominal Value:")], [sg.Input("", key=f"-PG{grp}_LIN{lin}_NV-", size=10, enable_events=True)]]),
                                sg.Column([[sg.Text("Currency:")], [sg.Combo(self.macro.iso3_list, default_value=iso3, key=f"-PG{grp}_LIN{lin}_CUR-", size=8, enable_events=True, readonly=True)]]),
                                sg.Column([[sg.Text("Year:")], [sg.Combo(list(range(self.current_year, 1950, -1)), default_value=year, key=f"-PG{grp}_LIN{lin}_CURYR-", enable_events=True, readonly=True)]]),
                                sg.Column([[sg.Text("CCF:")], [sg.Text("1.0", key=f"-PG{grp}_LIN{lin}_CCF-", size=8, relief="groove", border_width=1)]]),
                                sg.Column([[sg.Text("Real:")], [sg.Text("", key=f"-PG{grp}_LIN{lin}_RV-", size=10, relief="groove", border_width=1)]]),
                                sg.Column([[sg.Text("Adj Factor:")], [sg.Input("1.0", key=f"-PG{grp}_LIN{lin}_AF-", size=8, enable_events=True)]]),
                                sg.Column([[sg.Text("Real Adj:")], [sg.Text("", key=f"-PG{grp}_LIN{lin}_RAV-", size=10, relief="groove", border_width=1)]]),
                                sg.Column([[sg.Text("PDF:")], [sg.Combo(PDF_TYPES, default_value="None", key=f"-PG{grp}_LIN{lin}_MC_TYPE-", enable_events=True, size=15, readonly=True)]]),
                                sg.Column(
                                    [
                                        [sg.pin(sg.Text("PDF settings:", key=f"-PG{grp}_LIN{lin}_PDFSETTXT-", visible=False))],
                                        [sg.pin(sg.Text("", key=f"-PG{grp}_LIN{lin}_PDFSET-", relief="groove", border_width=1, visible=False))],
                                    ]
                                ),
                                sg.Column([[sg.Text("Comments:")], [sg.Multiline("", key=f"-PG{grp}_LIN{lin}_CM-", size=(28, 3))]]),
                            ]
                        ],
                    )
                ]
            ],
        )
        self.window.refresh()
        self.window["-PG_COLS-"].contents_changed()
        return lin

    def _add_scenario_tab(self) -> int:
        scn = self.n_scenarios
        self.n_scenarios += 1
        self.window["-QNT_TABGROUP-"].add_tab(
            sg.Tab(
                f"Scenario {scn}",
                [
                    [sg.Text(f"Scenario {scn} Description:"), sg.Multiline("", key=f"-QNT_SCN{scn}_DESC-", size=(45, 3))],
                    [sg.Button("Add Quantity Group", key=f"ADD_QNT_GROUP_SCN{scn}")],
                    [sg.Frame("", [[]], key=f"-QNT_SCENARIO_{scn}_FRAME-")],
                ],
                key=f"-QNT_SCENARIO_{scn}-",
            )
        )
        for grp, n_lines in self.qs_groups.items():
            self._add_quantity_group_ui(scn, grp)
            for lin in range(1, n_lines + 1):
                self._add_quantity_line_ui(scn, grp, lin)
        self.window.refresh()
        self.window["-QS_COLS-"].contents_changed()
        return scn

    def _add_quantity_group_ui(self, scn: int, grp: int) -> None:
        if scn == 0:
            grp_type_row = [
                sg.Text("Group Type:"),
                sg.Combo(["Costs", "Benefits"], default_value="Costs", key=f"-SCN{scn}_QG{grp}_GRP_TYPE-", size=10, enable_events=True, readonly=True),
            ]
        else:
            grp_type_row = [
                sg.Text("Group Type:"),
                sg.Input("Costs", key=f"-SCN{scn}_QG{grp}_GRP_TYPE-", disabled=True, size=10),
            ]
        self.window.extend_layout(
            self.window[f"-QNT_SCENARIO_{scn}_FRAME-"],
            [
                [
                    sg.Frame(
                        f"Quantity Group {grp}",
                        [
                            [sg.Text("Group ID:"), sg.Input("", key=f"-SCN{scn}_QG{grp}_ID-", size=16), *grp_type_row],
                            [
                                sg.Text("PDF:"),
                                sg.Combo(PDF_TYPES, default_value="None", key=f"-SCN{scn}_QG{grp}_MC_TYPE-", enable_events=True, size=16, readonly=True),
                                sg.pin(sg.Text("PDF settings:", key=f"-SCN{scn}_QG{grp}_PDFSETTXT-", visible=False)),
                                sg.pin(sg.Text("", key=f"-SCN{scn}_QG{grp}_PDFSET-", relief="groove", border_width=1, visible=False)),
                            ],
                            [sg.Button("Add Quantity Line", key=f"-ADD_TO_QG_{grp}-")],
                        ],
                        key=f"-SCN{scn}_QG{grp}-",
                    )
                ]
            ],
        )

    def _add_quantity_line_ui(self, scn: int, grp: int, lin: int) -> None:
        outcomes = ["None"] + [o.id for ev in self.events for o in ev.outcomes]
        self.window.extend_layout(
            self.window[f"-SCN{scn}_QG{grp}-"],
            [
                [
                    sg.Column([[sg.Text("Line ID:")], [sg.Input("", key=f"-SCN{scn}_QG{grp}_LIN{lin}_ID-", size=14)]]),
                    sg.Column([[sg.Text("Value:")], [sg.Combo(list(self.price_lookup.keys()), key=f"-SCN{scn}_QG{grp}_LIN{lin}_PRICE-", size=14, enable_events=True)]]),
                    sg.Column([[sg.Text("Price/Units:")], [sg.Text("", key=f"-SCN{scn}_QG{grp}_LIN{lin}_PRUN-", size=14, relief="groove", border_width=1)]]),
                    sg.Column([[sg.Text("Stakeholder:")], [sg.Combo(self.da_settings.stakeholders, key=f"-SCN{scn}_QG{grp}_LIN{lin}_STKE-", size=12)]]),
                    sg.Column([[sg.Text("Geography:")], [sg.Combo(self.da_settings.geographies, key=f"-SCN{scn}_QG{grp}_LIN{lin}_GEOZN-", size=12)]]),
                    sg.Column([[sg.Text("Period range:")], [sg.Multiline("", key=f"-SCN{scn}_QG{grp}_LIN{lin}_PRANGE-", size=(10, 3))]]),
                    sg.Column([[sg.Text("Quantity:")], [sg.Multiline("", key=f"-SCN{scn}_QG{grp}_LIN{lin}_PQUANT-", size=(12, 3))]]),
                    sg.Button("Plot", key=f"-SCN{scn}_QG{grp}_LIN{lin}_PGRAPH-"),
                    sg.Column([[sg.Text("PDF:")], [sg.Combo(PDF_TYPES, default_value="None", key=f"-SCN{scn}_QG{grp}_LIN{lin}_MC_TYPE-", enable_events=True, size=15, readonly=True)]]),
                    sg.Column(
                        [
                            [sg.pin(sg.Text("PDF settings:", key=f"-SCN{scn}_QG{grp}_LIN{lin}_PDFSETTXT-", visible=False))],
                            [sg.pin(sg.Text("", key=f"-SCN{scn}_QG{grp}_LIN{lin}_PDFSET-", relief="groove", border_width=1, visible=False))],
                        ]
                    ),
                    sg.Column([[sg.Text("Outcome:")], [sg.Combo(outcomes, default_value="None", key=f"-SCN{scn}_QG{grp}_LIN{lin}_DEPENDS-", size=12)]]),
                    sg.Column([[sg.Text("Comments:")], [sg.Multiline("", key=f"-SCN{scn}_QG{grp}_LIN{lin}_CM-", size=(24, 3))]]),
                ]
            ],
        )

    # ------------------------------------------------------------------
    # GUI <-> CBAConfig sync
    # ------------------------------------------------------------------
    def _update_pdf_display(self, prefix: str, pdf: PDFConfig) -> None:
        self.pdf_store[prefix] = pdf
        if pdf.is_active():
            self.window[f"{prefix}_PDFSETTXT-"].update(visible=True)
            self.window[f"{prefix}_PDFSET-"].update(format_pdf_summary(pdf), visible=True)
        else:
            self.window[f"{prefix}_PDFSETTXT-"].update(visible=False)
            self.window[f"{prefix}_PDFSET-"].update("", visible=False)

    def _refresh_prices_and_dropdowns(self, vals: dict) -> None:
        country = vals["-PR_COUNTRY-"]
        year = int(vals["-PR_YEAR-"])
        cur_range = vals["-PR_CUR_RANGE-"]
        cur_point = vals["-PR_CUR_POINT-"]

        iso3 = self.macro.country_to_iso3(country)
        cpi_val, cpi_yr = self.macro.cpi_numerator(iso3, year)
        exchr_home = self.macro.exchange_rate(iso3, year, cur_range, cur_point)
        self.window["-CPI_NUMRTXT-"].update(f"CPI conversion numerator: {np.around(cpi_val, 3)} (year {cpi_yr})")
        self.window["-EXCHR_TXT-"].update(f"Benchmark exchange rate: {iso3} {np.around(exchr_home, 3)}/USD")

        self.price_lookup.clear()
        for grp, n_lines in self.pr_groups.items():
            for lin in range(1, n_lines + 1):
                nv = vals.get(f"-PG{grp}_LIN{lin}_NV-", "")
                cur = vals.get(f"-PG{grp}_LIN{lin}_CUR-", iso3)
                yr = int(vals.get(f"-PG{grp}_LIN{lin}_CURYR-", year))
                af_raw = vals.get(f"-PG{grp}_LIN{lin}_AF-", "1.0") or "1.0"
                try:
                    af = float(af_raw)
                except ValueError:
                    af = 1.0
                if str(nv).strip() == "":
                    self.window[f"-PG{grp}_LIN{lin}_CCF-"].update("")
                    self.window[f"-PG{grp}_LIN{lin}_RV-"].update("")
                    self.window[f"-PG{grp}_LIN{lin}_RAV-"].update("")
                    continue
                ccf, rv, rav = self.macro.compute_real_adjusted_price(
                    nv, cur, yr, af, country, year, cur_range, cur_point
                )
                self.window[f"-PG{grp}_LIN{lin}_CCF-"].update(f"{ccf:.3f}")
                rv_disp = f"{rv:.3f}" if isinstance(rv, float) else str(rv)
                rav_disp = f"{rav:.3f}" if isinstance(rav, float) else str(rav)
                self.window[f"-PG{grp}_LIN{lin}_RV-"].update(rv_disp)
                self.window[f"-PG{grp}_LIN{lin}_RAV-"].update(rav_disp)

                pid = str(vals.get(f"-PG{grp}_LIN{lin}_ID-", "")).strip()
                units = str(vals.get(f"-PG{grp}_LIN{lin}_UN-", "")).strip()
                if pid:
                    self.price_lookup[pid] = (rav_disp, units)

        # Update Quantity Scenario price dropdowns and Price/Units readouts (fixes v1 L3570 bug!)
        price_ids = list(self.price_lookup.keys())
        for scn in range(self.n_scenarios):
            for grp, n_lines in self.qs_groups.items():
                for lin in range(1, n_lines + 1):
                    sel = str(vals.get(f"-SCN{scn}_QG{grp}_LIN{lin}_PRICE-", ""))
                    self.window[f"-SCN{scn}_QG{grp}_LIN{lin}_PRICE-"].update(values=price_ids, value=sel)
                    if sel in self.price_lookup:
                        rav_disp, units = self.price_lookup[sel]
                        self.window[f"-SCN{scn}_QG{grp}_LIN{lin}_PRUN-"].update(f"{rav_disp}/{units}")
                    else:
                        self.window[f"-SCN{scn}_QG{grp}_LIN{lin}_PRUN-"].update("")

    def _refresh_da_dropdowns(self, vals: dict) -> None:
        stks = self.da_settings.stakeholders
        geos = self.da_settings.geographies
        for scn in range(self.n_scenarios):
            for grp, n_lines in self.qs_groups.items():
                for lin in range(1, n_lines + 1):
                    self.window[f"-SCN{scn}_QG{grp}_LIN{lin}_STKE-"].update(
                        values=stks, value=vals.get(f"-SCN{scn}_QG{grp}_LIN{lin}_STKE-", "")
                    )
                    self.window[f"-SCN{scn}_QG{grp}_LIN{lin}_GEOZN-"].update(
                        values=geos, value=vals.get(f"-SCN{scn}_QG{grp}_LIN{lin}_GEOZN-", "")
                    )

    def _refresh_outcome_dropdowns(self, vals: dict) -> None:
        outcomes = ["None"] + [o.id for ev in self.events for o in ev.outcomes]
        for scn in range(self.n_scenarios):
            for grp, n_lines in self.qs_groups.items():
                for lin in range(1, n_lines + 1):
                    cur = vals.get(f"-SCN{scn}_QG{grp}_LIN{lin}_DEPENDS-", "None")
                    val = cur if cur in outcomes else "None"
                    self.window[f"-SCN{scn}_QG{grp}_LIN{lin}_DEPENDS-"].update(values=outcomes, value=val)

    def _update_dr_visibility(self, method: str) -> None:
        for k in (
            "-DR_MAINTXT-", "-DR_MAIN-", "-DR_SIGTXT-", "-DR_SIG-",
            "-DR_STEP_RANGETXT-", "-DR_STEP_RANGE-", "-DR_STEP_RATETXT-",
            "-DR_STEP_RATE-", "-DR_STEP_BASETXT-", "-DR_STEP_BASE-",
        ):
            self.window[k].update(visible=False)
        if method == "Constant":
            self.window["-DR_MAINTXT-"].update(visible=True)
            self.window["-DR_MAIN-"].update(visible=True)
        elif method == "Stepped":
            for k in ("-DR_STEP_RANGETXT-", "-DR_STEP_RANGE-", "-DR_STEP_RATETXT-", "-DR_STEP_RATE-", "-DR_STEP_BASETXT-", "-DR_STEP_BASE-"):
                self.window[k].update(visible=True)
        elif method == "Gamma time declining":
            for k in ("-DR_MAINTXT-", "-DR_MAIN-", "-DR_SIGTXT-", "-DR_SIG-"):
                self.window[k].update(visible=True)

    def collect_config(self, vals: dict) -> CBAConfig:
        """Read current GUI state into a clean CBAConfig object."""
        dr_method = vals["-DR_TYPE-"]
        dr_cfg = DiscountRateSettings(
            method=dr_method,
            discount_rate=float(vals.get("-DR_MAIN-", 0.0) or 0.0),
            discount_rate_sigma=float(vals.get("-DR_SIG-", 0.0) or 0.0),
            step_ranges=[s.strip() for s in str(vals.get("-DR_STEP_RANGE-", "")).splitlines() if s.strip()],
            step_rates=[float(s.strip()) for s in str(vals.get("-DR_STEP_RATE-", "")).splitlines() if s.strip()],
            step_thereafter=float(vals.get("-DR_STEP_BASE-", 0.0) or 0.0),
            pdf=self.pdf_store.get("-DR", PDFConfig()),
            comments=str(vals.get("-DR_CM-", "")),
        )

        functions: list[CustomFunction] = []
        for idx in range(1, self.n_functions + 1):
            fid = str(vals.get(f"-FNC{idx}_ID-", "")).strip()
            if not fid:
                continue
            functions.append(
                CustomFunction(
                    id=fid,
                    x_values=[float(s) for s in str(vals.get(f"-FNC{idx}_XVALS-", "")).splitlines() if s.strip()],
                    y_values=[float(s) for s in str(vals.get(f"-FNC{idx}_YVALS-", "")).splitlines() if s.strip()],
                    interpolation_method=str(vals.get(f"-FNC{idx}_INTERP-", "Linear")),
                    smoothing_parameter=float(vals.get(f"-FNC{idx}_SMOOTHSET-", 0.0) or 0.0),
                    comments=str(vals.get(f"-FNC{idx}_CM-", "")),
                )
            )

        parameters: list[Parameter] = []
        for idx in range(1, self.n_params + 1):
            pid = str(vals.get(f"-PAR{idx}_ID-", "")).strip()
            if not pid:
                continue
            parameters.append(
                Parameter(
                    id=pid,
                    period_ranges=[s.strip() for s in str(vals.get(f"-PAR{idx}_PRANGE-", "")).splitlines() if s.strip()],
                    values=[s.strip() for s in str(vals.get(f"-PAR{idx}_PVALUE-", "")).splitlines() if s.strip()],
                    pdf=self.pdf_store.get(f"-PAR{idx}", PDFConfig()),
                    comments=str(vals.get(f"-PAR{idx}_CM-", "")),
                )
            )

        price_groups: list[PriceGroup] = []
        for grp, n_lines in sorted(self.pr_groups.items()):
            p_lines: list[PriceLine] = []
            for lin in range(1, n_lines + 1):
                nv_raw = str(vals.get(f"-PG{grp}_LIN{lin}_NV-", "")).strip()
                try:
                    nv_val: float | str = float(nv_raw)
                except ValueError:
                    nv_val = nv_raw
                p_lines.append(
                    PriceLine(
                        id=str(vals.get(f"-PG{grp}_LIN{lin}_ID-", "")).strip(),
                        units=str(vals.get(f"-PG{grp}_LIN{lin}_UN-", "")).strip(),
                        nominal_value=nv_val,
                        currency=str(vals.get(f"-PG{grp}_LIN{lin}_CUR-", "AUS")),
                        value_year=int(vals.get(f"-PG{grp}_LIN{lin}_CURYR-", self.current_year)),
                        adjustment_factor=float(vals.get(f"-PG{grp}_LIN{lin}_AF-", 1.0) or 1.0),
                        pdf=self.pdf_store.get(f"-PG{grp}_LIN{lin}", PDFConfig()),
                        comments=str(vals.get(f"-PG{grp}_LIN{lin}_CM-", "")),
                    )
                )
            price_groups.append(
                PriceGroup(
                    id=str(vals.get(f"-PG{grp}_ID-", "")).strip(),
                    pdf=self.pdf_store.get(f"-PG{grp}", PDFConfig()),
                    lines=p_lines,
                )
            )

        rp_cfg = ReferencePriceSettings(
            country=str(vals["-PR_COUNTRY-"]),
            year=int(vals["-PR_YEAR-"]),
            currency_conversion_range=str(vals["-PR_CUR_RANGE-"]),
            currency_conversion_measure=str(vals["-PR_CUR_POINT-"]),
            groups=price_groups,
        )

        scenarios: list[QuantityScenario] = []
        for scn in range(self.n_scenarios):
            q_groups: list[QuantityGroup] = []
            for grp, n_lines in sorted(self.qs_groups.items()):
                q_lines: list[QuantityLine] = []
                for lin in range(1, n_lines + 1):
                    q_lines.append(
                        QuantityLine(
                            id=str(vals.get(f"-SCN{scn}_QG{grp}_LIN{lin}_ID-", "")).strip(),
                            value=str(vals.get(f"-SCN{scn}_QG{grp}_LIN{lin}_PRICE-", "")).strip(),
                            stakeholder_group=str(vals.get(f"-SCN{scn}_QG{grp}_LIN{lin}_STKE-", "")).strip(),
                            geographic_zone=str(vals.get(f"-SCN{scn}_QG{grp}_LIN{lin}_GEOZN-", "")).strip(),
                            period_ranges=[s.strip() for s in str(vals.get(f"-SCN{scn}_QG{grp}_LIN{lin}_PRANGE-", "")).splitlines() if s.strip()],
                            quantities=[s.strip() for s in str(vals.get(f"-SCN{scn}_QG{grp}_LIN{lin}_PQUANT-", "")).splitlines() if s.strip()],
                            pdf=self.pdf_store.get(f"-SCN{scn}_QG{grp}_LIN{lin}", PDFConfig()),
                            outcome_dependency=str(vals.get(f"-SCN{scn}_QG{grp}_LIN{lin}_DEPENDS-", "None")),
                            comments=str(vals.get(f"-SCN{scn}_QG{grp}_LIN{lin}_CM-", "")),
                        )
                    )
                q_groups.append(
                    QuantityGroup(
                        id=str(vals.get(f"-SCN{scn}_QG{grp}_ID-", "")).strip(),
                        group_value_type=str(vals.get(f"-SCN0_QG{grp}_GRP_TYPE-", "Costs")),
                        pdf=self.pdf_store.get(f"-SCN{scn}_QG{grp}", PDFConfig()),
                        lines=q_lines,
                    )
                )
            scenarios.append(
                QuantityScenario(
                    scenario_index=scn,
                    description=str(vals.get(f"-QNT_SCN{scn}_DESC-", "")),
                    groups=q_groups,
                )
            )

        return CBAConfig(
            monte_carlo=MonteCarloSettings(
                seed=int(vals.get("-RES_SET_SEED-", 42)),
                n_simulations=int(vals.get("-RES_NUM_SIMS-", 50000)),
            ),
            discount_rate=dr_cfg,
            distribution_analysis=self.da_settings,
            functions=functions,
            parameters=parameters,
            reference_prices=rp_cfg,
            events=self.events,
            scenarios=scenarios,
        )

    def apply_config(self, cfg: CBAConfig) -> None:
        """Populate the GUI widgets from a loaded CBAConfig."""
        # Monte Carlo
        self.window["-RES_SET_SEED-"].update(str(cfg.monte_carlo.seed))
        self.window["-RES_NUM_SIMS-"].update(str(cfg.monte_carlo.n_simulations))

        # Discount rate
        dr = cfg.discount_rate
        self.window["-DR_TYPE-"].update(dr.method)
        self._update_dr_visibility(dr.method)
        self.window["-DR_MAIN-"].update(str(dr.discount_rate))
        self.window["-DR_SIG-"].update(str(dr.discount_rate_sigma))
        self.window["-DR_STEP_RANGE-"].update("\n".join(dr.step_ranges))
        self.window["-DR_STEP_RATE-"].update("\n".join(map(str, dr.step_rates)))
        self.window["-DR_STEP_BASE-"].update(str(dr.step_thereafter))
        self.window["-DR_MC_TYPE-"].update(dr.pdf.pdf_type)
        self.window["-DR_CM-"].update(dr.comments)
        self._update_pdf_display("-DR", dr.pdf)

        # Distribution analysis
        self.da_settings = cfg.distribution_analysis
        self.window["-DA_STKGRP-"].update("\n".join(self.da_settings.stakeholders))
        self.window["-DA_GEOGRP-"].update("\n".join(self.da_settings.geographies))
        if self.da_settings.has_data():
            self.window["-DA_BASIC-"].update(disabled=False)
            self.window["-DA_INCOME-"].update(disabled=False)
            self.window["-DA_TABLE_DISPLAY-"].update(format_weight_table(self.da_settings), visible=True)

        # Functions
        for idx, f in enumerate(cfg.functions, start=1):
            while self.n_functions < idx:
                self._add_function_row()
            self.window[f"-FNC{idx}_ID-"].update(f.id)
            self.window[f"-FNC{idx}_XVALS-"].update("\n".join(map(str, f.x_values)))
            self.window[f"-FNC{idx}_YVALS-"].update("\n".join(map(str, f.y_values)))
            self.window[f"-FNC{idx}_INTERP-"].update(f.interpolation_method)
            self.window[f"-FNC{idx}_SMOOTHSET-"].update(str(f.smoothing_parameter))
            self.window[f"-FNC{idx}_CM-"].update(f.comments)

        # Parameters
        for idx, p in enumerate(cfg.parameters, start=1):
            while self.n_params < idx:
                self._add_parameter_row()
            self.window[f"-PAR{idx}_ID-"].update(p.id)
            self.window[f"-PAR{idx}_PRANGE-"].update("\n".join(p.period_ranges))
            self.window[f"-PAR{idx}_PVALUE-"].update("\n".join(p.values))
            self.window[f"-PAR{idx}_MC_TYPE-"].update(p.pdf.pdf_type)
            self.window[f"-PAR{idx}_CM-"].update(p.comments)
            self._update_pdf_display(f"-PAR{idx}", p.pdf)

        # Reference prices
        rp = cfg.reference_prices
        self.window["-PR_COUNTRY-"].update(rp.country)
        self.window["-PR_YEAR-"].update(rp.year)
        self.window["-PR_CUR_RANGE-"].update(rp.currency_conversion_range)
        self.window["-PR_CUR_POINT-"].update(rp.currency_conversion_measure)

        for g_idx, grp in enumerate(rp.groups, start=1):
            while g_idx not in self.pr_groups:
                self._add_price_group()
            self.window[f"-PG{g_idx}_ID-"].update(grp.id)
            self.window[f"-PG{g_idx}_MC_TYPE-"].update(grp.pdf.pdf_type)
            self._update_pdf_display(f"-PG{g_idx}", grp.pdf)
            for l_idx, lin in enumerate(grp.lines, start=1):
                while self.pr_groups[g_idx] < l_idx:
                    self._add_price_line(g_idx, rp.country, rp.year)
                self.window[f"-PG{g_idx}_LIN{l_idx}_ID-"].update(lin.id)
                self.window[f"-PG{g_idx}_LIN{l_idx}_UN-"].update(lin.units)
                self.window[f"-PG{g_idx}_LIN{l_idx}_NV-"].update(str(lin.nominal_value))
                self.window[f"-PG{g_idx}_LIN{l_idx}_CUR-"].update(lin.currency)
                self.window[f"-PG{g_idx}_LIN{l_idx}_CURYR-"].update(lin.value_year)
                self.window[f"-PG{g_idx}_LIN{l_idx}_AF-"].update(str(lin.adjustment_factor))
                self.window[f"-PG{g_idx}_LIN{l_idx}_MC_TYPE-"].update(lin.pdf.pdf_type)
                self.window[f"-PG{g_idx}_LIN{l_idx}_CM-"].update(lin.comments)
                self._update_pdf_display(f"-PG{g_idx}_LIN{l_idx}", lin.pdf)

        # Event model
        self.events = list(cfg.events)

        # Quantity scenarios
        for scn_obj in cfg.scenarios:
            scn = scn_obj.scenario_index
            while self.n_scenarios <= scn:
                self._add_scenario_tab()
            self.window[f"-QNT_SCN{scn}_DESC-"].update(scn_obj.description)
            for g_idx, grp in enumerate(scn_obj.groups, start=1):
                while g_idx not in self.qs_groups:
                    self.qs_groups[g_idx] = 0
                    for s in range(self.n_scenarios):
                        self._add_quantity_group_ui(s, g_idx)
                self.window[f"-SCN{scn}_QG{g_idx}_ID-"].update(grp.id)
                self.window[f"-SCN{scn}_QG{g_idx}_GRP_TYPE-"].update(grp.group_value_type)
                self.window[f"-SCN{scn}_QG{g_idx}_MC_TYPE-"].update(grp.pdf.pdf_type)
                self._update_pdf_display(f"-SCN{scn}_QG{g_idx}", grp.pdf)
                for l_idx, lin in enumerate(grp.lines, start=1):
                    while self.qs_groups[g_idx] < l_idx:
                        self.qs_groups[g_idx] += 1
                        for s in range(self.n_scenarios):
                            self._add_quantity_line_ui(s, g_idx, self.qs_groups[g_idx])
                    self.window[f"-SCN{scn}_QG{g_idx}_LIN{l_idx}_ID-"].update(lin.id)
                    self.window[f"-SCN{scn}_QG{g_idx}_LIN{l_idx}_PRICE-"].update(lin.value)
                    self.window[f"-SCN{scn}_QG{g_idx}_LIN{l_idx}_STKE-"].update(lin.stakeholder_group)
                    self.window[f"-SCN{scn}_QG{g_idx}_LIN{l_idx}_GEOZN-"].update(lin.geographic_zone)
                    self.window[f"-SCN{scn}_QG{g_idx}_LIN{l_idx}_PRANGE-"].update("\n".join(lin.period_ranges))
                    self.window[f"-SCN{scn}_QG{g_idx}_LIN{l_idx}_PQUANT-"].update("\n".join(lin.quantities))
                    self.window[f"-SCN{scn}_QG{g_idx}_LIN{l_idx}_MC_TYPE-"].update(lin.pdf.pdf_type)
                    self.window[f"-SCN{scn}_QG{g_idx}_LIN{l_idx}_DEPENDS-"].update(lin.outcome_dependency)
                    self.window[f"-SCN{scn}_QG{g_idx}_LIN{l_idx}_CM-"].update(lin.comments)
                    self._update_pdf_display(f"-SCN{scn}_QG{g_idx}_LIN{l_idx}", lin.pdf)

        self.window.refresh()
        self.window["-PG_COLS-"].contents_changed()
        self.window["-QS_COLS-"].contents_changed()
        _, vals = self.window.read(timeout=0)
        if vals:
            self._refresh_prices_and_dropdowns(vals)
            self._refresh_da_dropdowns(vals)
            self._refresh_outcome_dropdowns(vals)

    # ------------------------------------------------------------------
    # Main event loop
    # ------------------------------------------------------------------
    def run(self) -> None:
        while True:
            event, vals = self.window.read(timeout=50)
            if event == sg.WIN_CLOSED:
                break

            # Poll any open results windows
            for rw in list(self.result_windows):
                rw.poll()
                if rw.closed:
                    self.result_windows.remove(rw)

            if event == "__TIMEOUT__":
                continue

            # File menu
            if event == "New":
                if sg.popup_yes_no("Reset all inputs and start a new model?", title="New Model") == "Yes":
                    self._reset_window()
            elif event == "From .json":
                path = sg.popup_get_file("Select JSON settings file", file_types=(("JSON", "*.json"),))
                if path:
                    try:
                        cfg = load_json(path)
                    except Exception as exc:
                        sg.popup_error(f"Failed to load JSON:\n{exc}")
                    else:
                        self._reset_window()
                        self.apply_config(cfg)
            elif event == "From .xlsx":
                path = sg.popup_get_file("Select Excel settings file", file_types=(("Excel", "*.xlsx"),))
                if path:
                    try:
                        cfg = load_xlsx(path)
                    except Exception as exc:
                        sg.popup_error(f"Failed to load Excel:\n{exc}")
                    else:
                        self._reset_window()
                        self.apply_config(cfg)
            elif event == "Save Settings":
                path = sg.popup_get_file("Save settings as:", save_as=True, file_types=(("JSON", "*.json"),))
                if path:
                    try:
                        save_json(self.collect_config(vals), path)
                    except Exception as exc:
                        sg.popup_error(f"Failed to save settings:\n{exc}")

            # World Bank updates
            elif event == "Update CPI from WorldBank":
                try:
                    ok = self.macro.update_cpi_from_worldbank(self.current_year)
                    sg.popup_quick_message("CPI updated!" if ok else "World Bank API request failed.")
                except Exception as exc:
                    sg.popup_error(f"Failed to update CPI from World Bank:\n{exc}")
            elif event == "Update Exchange Rates from WorldBank":
                try:
                    ok = self.macro.update_exchange_rates_from_worldbank(self.current_year)
                    sg.popup_quick_message("Exchange rates updated!" if ok else "World Bank API request failed.")
                except Exception as exc:
                    sg.popup_error(f"Failed to update exchange rates from World Bank:\n{exc}")

            # Discount rate
            elif event == "-DR_TYPE-":
                self._update_dr_visibility(vals["-DR_TYPE-"])

            # Distribution analysis
            elif event in ("-DA_STKGRP-", "-DA_GEOGRP-"):
                stks = [s.strip() for s in vals["-DA_STKGRP-"].splitlines() if s.strip()]
                geos = [g.strip() for g in vals["-DA_GEOGRP-"].splitlines() if g.strip()]
                self.da_settings = DistributionAnalysisSettings(
                    mode="simple",
                    stakeholders=stks,
                    geographies=geos,
                    weight_matrix=[[1.0] * len(geos) for _ in stks],
                )
                has = self.da_settings.has_data()
                self.window["-DA_BASIC-"].update(disabled=not has)
                self.window["-DA_INCOME-"].update(disabled=not has)
                self.window["-DA_TABLE_DISPLAY-"].update(
                    format_weight_table(self.da_settings) if has else "", visible=has
                )
                self._refresh_da_dropdowns(vals)

            elif event == "-DA_BASIC-":
                updated = open_simple_weight_matrix_popup(self.window, self.da_settings)
                if updated is not None:
                    self.da_settings = updated
                    self.window["-DA_TABLE_DISPLAY-"].update(format_weight_table(self.da_settings))

            elif event == "-DA_INCOME-":
                updated = open_income_weight_matrix_popup(self.window, self.da_settings)
                if updated is not None:
                    self.da_settings = updated
                    self.window["-DA_TABLE_DISPLAY-"].update(format_weight_table(self.da_settings))

            # Functions & parameters
            elif event == "-ADD_FUNCTION-":
                self._add_function_row()
            elif isinstance(event, str) and re.match(r"-FNC\d+_INTERP-", event):
                idx = int(re.findall(r"\d+", event)[0])
                is_smooth = vals[event] == "Smoothed cubic spline"
                self.window[f"-FNC{idx}_SMOOTHTXT-"].update(visible=is_smooth)
                self.window[f"-FNC{idx}_SMOOTHSET-"].update(visible=is_smooth)
            elif isinstance(event, str) and re.match(r"-FNC\d+_GRAPH-", event):
                idx = int(re.findall(r"\d+", event)[0])
                f_cfg = CustomFunction(
                    id=vals[f"-FNC{idx}_ID-"],
                    x_values=[float(s) for s in vals[f"-FNC{idx}_XVALS-"].splitlines() if s.strip()],
                    y_values=[float(s) for s in vals[f"-FNC{idx}_YVALS-"].splitlines() if s.strip()],
                    interpolation_method=vals[f"-FNC{idx}_INTERP-"],
                    smoothing_parameter=float(vals[f"-FNC{idx}_SMOOTHSET-"] or 0.0),
                )
                open_function_plot_popup(self.window, f_cfg)
            elif event == "-ADD_PARAM-":
                self._add_parameter_row()

            # Reference prices
            elif event == "-ADD_PRICE_GROUP-":
                grp = self._add_price_group()
                self._add_price_line(grp, vals["-PR_COUNTRY-"], int(vals["-PR_YEAR-"]))
            elif isinstance(event, str) and re.match(r"-ADD_TO_PG_\d+-", event):
                grp = int(re.findall(r"\d+", event)[0])
                self._add_price_line(grp, vals["-PR_COUNTRY-"], int(vals["-PR_YEAR-"]))
            elif event in ("-PR_COUNTRY-", "-PR_YEAR-", "-PR_CUR_RANGE-", "-PR_CUR_POINT-") or (
                isinstance(event, str)
                and (
                    re.match(r"-PG\d+_LIN\d+_(ID|UN|NV|CUR|CURYR|AF)-", event)
                    or re.match(r"-SCN\d+_QG\d+_LIN\d+_PRICE-", event)
                )
            ):
                self._refresh_prices_and_dropdowns(vals)

            # Quantity scenarios & event builder
            elif event == "-ADD_SCENARIO-":
                self._add_scenario_tab()
                self._refresh_prices_and_dropdowns(vals)
                self._refresh_da_dropdowns(vals)
                self._refresh_outcome_dropdowns(vals)
            elif event == "-EVENT_BUILDER-":
                updated_events = open_event_model_builder(self.window, self.events, self.n_scenarios)
                if updated_events is not None:
                    self.events = updated_events
                    self._refresh_outcome_dropdowns(vals)
            elif isinstance(event, str) and re.match(r"ADD_QNT_GROUP_SCN\d+", event):
                new_grp = len(self.qs_groups) + 1
                self.qs_groups[new_grp] = 0
                for s in range(self.n_scenarios):
                    self._add_quantity_group_ui(s, new_grp)
                self.window.refresh()
                self.window["-QS_COLS-"].contents_changed()
            elif isinstance(event, str) and re.match(r"-ADD_TO_QG_\d+-", event):
                grp = int(re.findall(r"\d+", event)[0])
                self.qs_groups[grp] += 1
                for s in range(self.n_scenarios):
                    self._add_quantity_line_ui(s, grp, self.qs_groups[grp])
                self.window.refresh()
                self.window["-QS_COLS-"].contents_changed()
            elif isinstance(event, str) and re.match(r"-SCN0_QG\d+_GRP_TYPE-", event):
                grp = int(re.findall(r"\d+", event)[1])
                for s in range(1, self.n_scenarios):
                    self.window[f"-SCN{s}_QG{grp}_GRP_TYPE-"].update(vals[event])
            elif isinstance(event, str) and re.match(r"-SCN\d+_QG\d+_LIN\d+_PGRAPH-", event):
                scn, grp, lin = [int(n) for n in re.findall(r"\d+", event)]
                pr_lines = [s.strip() for s in vals[f"-SCN{scn}_QG{grp}_LIN{lin}_PRANGE-"].splitlines() if s.strip()]
                q_lines = [s.strip() for s in vals[f"-SCN{scn}_QG{grp}_LIN{lin}_PQUANT-"].splitlines() if s.strip()]
                open_quantity_plot_popup(self.window, pr_lines, q_lines)

            # All PDF dropdowns (Discount Rate, Parameters, Price Groups/Lines, Quantity Groups/Lines)
            elif isinstance(event, str) and event.endswith("_MC_TYPE-"):
                prefix = event.replace("_MC_TYPE-", "")
                chosen_type = vals[event]
                updated_pdf = open_pdf_settings_popup(self.window, chosen_type, self.pdf_store.get(prefix))
                if updated_pdf is not None:
                    self._update_pdf_display(prefix, updated_pdf)
                else:
                    prev = self.pdf_store.get(prefix, PDFConfig())
                    self.window[event].update(prev.pdf_type)

            # Run Monte Carlo simulation
            elif event == "-RES_RUN-":
                try:
                    cfg = self.collect_config(vals)
                    errors = validate_config(cfg)
                    if errors:
                        bullet_list = "\n".join(f"• {err}" for err in errors)
                        sg.popup_scrolled(
                            f"Please fix the following issues before running:\n\n{bullet_list}",
                            title="Model Validation Errors",
                        )
                        continue
                    sim_run = run_simulation(cfg, self.macro)
                    self.run_counter += 1
                    self.result_windows.append(ResultsWindow(self.run_counter, sim_run))
                except Exception as exc:
                    sg.popup_error(f"Simulation error:\n{type(exc).__name__}: {exc}")

        self.window.close()
