"""Event Model Builder modal window for configuring probabilistic event-outcome chains."""

from __future__ import annotations

import re

import FreeSimpleGUI as sg

from ..models import EventOutcome, ModelEvent, OutcomeScenarioSettings


def open_event_model_builder(
    parent_window: sg.Window,
    existing_events: list[ModelEvent],
    n_scenarios: int,
) -> list[ModelEvent] | None:
    """Open modal Event Model Builder and return updated list of ModelEvent on Submit."""
    parent_window.disable()

    # Working counts: event_idx (1-based) -> number of outcomes
    event_outcome_counts: dict[int, int] = {}
    seed_vals: dict[str, object] = {}

    for e_idx, ev in enumerate(existing_events, start=1):
        event_outcome_counts[e_idx] = len(ev.outcomes)
        seed_vals[f"-EV{e_idx}_ID-"] = ev.id
        seed_vals[f"-EV{e_idx}_DEPS-"] = list(ev.depends_on)
        for o_idx, out in enumerate(ev.outcomes, start=1):
            seed_vals[f"-EV{e_idx}_OUT{o_idx}_ID-"] = out.id
            for scn in range(n_scenarios):
                scn_cfg = out.scenarios.get(scn)
                if scn_cfg:
                    seed_vals[f"-EV{e_idx}_OUT{o_idx}_S{scn}_RANGE-"] = "\n".join(scn_cfg.period_ranges)
                    seed_vals[f"-EV{e_idx}_OUT{o_idx}_S{scn}_WEIGHT-"] = "\n".join(scn_cfg.outcome_weights)
                    seed_vals[f"-EV{e_idx}_OUT{o_idx}_S{scn}_NOREPS-"] = str(scn_cfg.periods_without_repeat)
                    seed_vals[f"-EV{e_idx}_OUT{o_idx}_S{scn}_MAXREPS-"] = str(scn_cfg.max_repeats)

    def _all_outcome_ids(vals_map: dict, exclude_event: int | None = None) -> list[str]:
        out_ids: list[str] = []
        for k, v in vals_map.items():
            m = re.match(r"-EV(\d+)_OUT\d+_ID-", str(k))
            if m:
                if exclude_event is not None and int(m.group(1)) == exclude_event:
                    continue
                if str(v).strip():
                    out_ids.append(str(v).strip())
        return out_ids

    def _add_event_ui(win: sg.Window, e_idx: int) -> None:
        ev_id = str(seed_vals.get(f"-EV{e_idx}_ID-", f"E{e_idx}"))
        deps = list(seed_vals.get(f"-EV{e_idx}_DEPS-", []))
        win.extend_layout(
            win["-EV_CONTAINER-"],
            [
                [
                    sg.Frame(
                        f"Event {e_idx}",
                        [
                            [
                                sg.Text("Event ID:"),
                                sg.Input(ev_id, key=f"-EV{e_idx}_ID-", size=14),
                                sg.Button("Add Outcome", key=f"-ADD_OUT_{e_idx}-"),
                            ],
                            [
                                sg.Text("Depends on outcomes:"),
                                sg.Listbox(
                                    values=_all_outcome_ids(seed_vals, exclude_event=e_idx),
                                    default_values=deps,
                                    select_mode=sg.LISTBOX_SELECT_MODE_MULTIPLE,
                                    size=(20, 3),
                                    key=f"-EV{e_idx}_DEPS-",
                                    enable_events=True,
                                ),
                                sg.Text(str(deps), key=f"-EV{e_idx}_DEPS_TXT-"),
                            ],
                            [sg.Frame("", [[]], key=f"-EV{e_idx}_OUTS_FRAME-")],
                        ],
                        key=f"-EV_FRAME_{e_idx}-",
                    )
                ]
            ],
        )

    def _add_outcome_ui(win: sg.Window, e_idx: int, o_idx: int) -> None:
        out_id = str(seed_vals.get(f"-EV{e_idx}_OUT{o_idx}_ID-", f"E{e_idx}_O{o_idx}"))
        row = [
            sg.Column(
                [
                    [sg.Text(f"Event {e_idx}, Outcome {o_idx}")],
                    [sg.Text("Outcome ID:"), sg.Input(out_id, key=f"-EV{e_idx}_OUT{o_idx}_ID-", size=14, enable_events=True)],
                ]
            )
        ]
        for scn in range(n_scenarios):
            d_rng = str(seed_vals.get(f"-EV{e_idx}_OUT{o_idx}_S{scn}_RANGE-", "..." if scn == 0 else "<<<"))
            d_w = str(seed_vals.get(f"-EV{e_idx}_OUT{o_idx}_S{scn}_WEIGHT-", "1.0" if scn == 0 else "<<<"))
            d_nr = str(seed_vals.get(f"-EV{e_idx}_OUT{o_idx}_S{scn}_NOREPS-", "0" if scn == 0 else "<<<"))
            d_mr = str(seed_vals.get(f"-EV{e_idx}_OUT{o_idx}_S{scn}_MAXREPS-", "None" if scn == 0 else "<<<"))

            row.append(
                sg.Column(
                    [
                        [sg.Text(f"Scenario {scn}")],
                        [
                            sg.Column([[sg.Text("Range:")], [sg.Multiline(d_rng, key=f"-EV{e_idx}_OUT{o_idx}_S{scn}_RANGE-", size=(10, 3))]]),
                            sg.Column([[sg.Text("Weight:")], [sg.Multiline(d_w, key=f"-EV{e_idx}_OUT{o_idx}_S{scn}_WEIGHT-", size=(10, 3))]]),
                            sg.Column([[sg.Text("Cooldown:")], [sg.Input(d_nr, key=f"-EV{e_idx}_OUT{o_idx}_S{scn}_NOREPS-", size=8)]]),
                            sg.Column([[sg.Text("Max reps:")], [sg.Input(d_mr, key=f"-EV{e_idx}_OUT{o_idx}_S{scn}_MAXREPS-", size=8)]]),
                            sg.VerticalSeparator(),
                        ],
                    ]
                )
            )
        win.extend_layout(win[f"-EV{e_idx}_OUTS_FRAME-"], [row])

    layout = [
        [sg.Button("Add Event", key="-ADD_EVENT-")],
        [
            sg.Column(
                [[sg.Frame("", [[]], key="-EV_CONTAINER-")]],
                key="-EV_SCROLL-",
                scrollable=True,
                size=(1150, 600),
            )
        ],
        [sg.Button("Submit", key="-SUBMIT-"), sg.Button("Cancel")],
    ]

    win = sg.Window("Event Model Builder", layout, finalize=True, resizable=True, modal=True)

    for e_idx in sorted(event_outcome_counts.keys()):
        _add_event_ui(win, e_idx)
        for o_idx in range(1, event_outcome_counts[e_idx] + 1):
            _add_outcome_ui(win, e_idx, o_idx)
    win.refresh()
    win["-EV_SCROLL-"].contents_changed()

    result: list[ModelEvent] | None = None
    while True:
        ev, vals = win.read()
        if ev in (sg.WIN_CLOSED, "Cancel"):
            break

        if ev == "-ADD_EVENT-":
            new_e = len(event_outcome_counts) + 1
            event_outcome_counts[new_e] = 0
            _add_event_ui(win, new_e)
            win.refresh()
            win["-EV_SCROLL-"].contents_changed()

        elif isinstance(ev, str) and ev.startswith("-ADD_OUT_"):
            e_idx = int(re.findall(r"\d+", ev)[0])
            event_outcome_counts[e_idx] += 1
            o_idx = event_outcome_counts[e_idx]
            _add_outcome_ui(win, e_idx, o_idx)
            vals[f"-EV{e_idx}_OUT{o_idx}_ID-"] = f"E{e_idx}_O{o_idx}"
            # Refresh dependency listboxes
            for other_e in event_outcome_counts:
                old_sel = vals.get(f"-EV{other_e}_DEPS-", [])
                avail = _all_outcome_ids(vals, exclude_event=other_e)
                win[f"-EV{other_e}_DEPS-"].update(values=avail)
                idxs = [avail.index(s) for s in old_sel if s in avail]
                win[f"-EV{other_e}_DEPS-"].update(set_to_index=idxs)
            win.refresh()
            win["-EV_SCROLL-"].contents_changed()

        elif isinstance(ev, str) and re.match(r"-EV\d+_OUT\d+_ID-", ev):
            for other_e in event_outcome_counts:
                old_sel = vals.get(f"-EV{other_e}_DEPS-", [])
                avail = _all_outcome_ids(vals, exclude_event=other_e)
                win[f"-EV{other_e}_DEPS-"].update(values=avail)
                idxs = [avail.index(s) for s in old_sel if s in avail]
                win[f"-EV{other_e}_DEPS-"].update(set_to_index=idxs)

        elif isinstance(ev, str) and re.match(r"-EV\d+_DEPS-", ev):
            e_idx = int(re.findall(r"\d+", ev)[0])
            win[f"-EV{e_idx}_DEPS_TXT-"].update(str(vals[ev]))

        elif ev == "-SUBMIT-":
            built: list[ModelEvent] = []
            for e_idx in sorted(event_outcome_counts.keys()):
                outcomes: list[EventOutcome] = []
                for o_idx in range(1, event_outcome_counts[e_idx] + 1):
                    scn_map: dict[int, OutcomeScenarioSettings] = {}
                    for scn in range(n_scenarios):
                        rng_lines = [
                            s.strip()
                            for s in str(vals.get(f"-EV{e_idx}_OUT{o_idx}_S{scn}_RANGE-", "...")).splitlines()
                            if s.strip()
                        ]
                        w_lines = [
                            s.strip()
                            for s in str(vals.get(f"-EV{e_idx}_OUT{o_idx}_S{scn}_WEIGHT-", "1.0")).splitlines()
                            if s.strip()
                        ]
                        scn_map[scn] = OutcomeScenarioSettings(
                            period_ranges=rng_lines or ["..."],
                            outcome_weights=w_lines or ["1.0"],
                            periods_without_repeat=str(vals.get(f"-EV{e_idx}_OUT{o_idx}_S{scn}_NOREPS-", "0")).strip(),
                            max_repeats=str(vals.get(f"-EV{e_idx}_OUT{o_idx}_S{scn}_MAXREPS-", "None")).strip(),
                        )
                    outcomes.append(
                        EventOutcome(
                            id=str(vals.get(f"-EV{e_idx}_OUT{o_idx}_ID-", f"E{e_idx}_O{o_idx}")).strip(),
                            scenarios=scn_map,
                        )
                    )
                built.append(
                    ModelEvent(
                        id=str(vals.get(f"-EV{e_idx}_ID-", f"E{e_idx}")).strip(),
                        depends_on=list(vals.get(f"-EV{e_idx}_DEPS-", [])),
                        outcomes=outcomes,
                    )
                )
            result = built
            break

    win.close()
    parent_window.enable()
    parent_window.bring_to_front()
    return result
