"""Refresh data/cpi.csv and data/exchr.csv (run locally or via GitHub Actions).

Usage:
    python scripts/update_macro_data.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rubics.macro_data import MacroDataStore


def _run_with_retries(label: str, fn, attempts: int = 3, delay_sec: int = 10) -> bool:
    for attempt in range(1, attempts + 1):
        try:
            ok = fn()
            if ok:
                print(f"[OK] {label} updated successfully (attempt {attempt}).")
                return True
            print(f"[WARN] {label} returned no data (attempt {attempt}/{attempts}).")
        except Exception as exc:
            print(f"[WARN] {label} failed on attempt {attempt}/{attempts}: {exc}")
        if attempt < attempts:
            time.sleep(delay_sec)
    print(f"[SKIP] {label} could not be updated; keeping existing CSV intact.")
    return False


def main() -> None:
    store = MacroDataStore(ROOT / "data")

    cpi_ok = _run_with_retries(
        "CPI (Our World in Data / World Bank)",
        lambda: store.update_cpi_from_worldbank(prefer_github=False, timeout=90),
    )
    fx_ok = _run_with_retries(
        "Exchange Rates (World Bank)",
        lambda: store.update_exchange_rates_from_worldbank(prefer_github=False, timeout=90),
    )

    if not cpi_ok and not fx_ok:
        print("Neither CPI nor Exchange Rates could be refreshed.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
