"""Macroeconomic reference data (CPI, exchange rates, country codes) and World Bank updates."""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pandas as pd
import requests


EXCHR_PERIOD_MAP: dict[str, int | str] = {
    "1 year": 1,
    "2 years": 2,
    "5 years": 5,
    "10 years": 10,
    "20 years": 20,
    "All dates": "all",
    "All Dates": "all",  # backward-compatible alias
}


def find_data_dir(explicit_dir: str | Path | None = None) -> Path:
    """Locate the directory containing cpi.csv, exchr.csv, and econ_codes.csv."""
    candidates: list[Path] = []
    if explicit_dir is not None:
        candidates.append(Path(explicit_dir))

    meipass = getattr(sys, "_MEIPASS", None)
    if meipass is not None:
        candidates.extend([Path(meipass) / "data", Path(meipass)])

    pkg_root = Path(__file__).resolve().parent.parent
    candidates.extend(
        [
            pkg_root / "data",
            pkg_root,
            pkg_root.parent,
            Path.cwd() / "data",
            Path.cwd(),
            Path.cwd().parent,
        ]
    )

    for folder in candidates:
        if (
            (folder / "cpi.csv").exists()
            and (folder / "exchr.csv").exists()
            and (folder / "econ_codes.csv").exists()
        ):
            return folder

    raise FileNotFoundError(
        "Could not locate cpi.csv, exchr.csv, and econ_codes.csv. "
        f"Checked: {[str(p) for p in candidates]}"
    )


class MacroDataStore:
    """Encapsulates CPI, exchange rate, and ISO3 country lookup tables."""

    def __init__(self, data_dir: str | Path | None = None) -> None:
        self.data_dir = find_data_dir(data_dir)
        self.cpi_table: pd.DataFrame = pd.read_csv(self.data_dir / "cpi.csv", index_col="economy")
        self.exchr_table: pd.DataFrame = pd.read_csv(self.data_dir / "exchr.csv", index_col="economy")
        self.econ_codes: pd.DataFrame = pd.read_csv(self.data_dir / "econ_codes.csv", index_col="economy")

    @property
    def iso3_list(self) -> list[str]:
        return list(self.cpi_table.index.values)

    @property
    def country_names(self) -> list[str]:
        return list(self.econ_codes[self.econ_codes["ISO3"].isin(self.iso3_list)].index.values)

    def country_to_iso3(self, country_name: str) -> str:
        return str(self.econ_codes.loc[country_name, "ISO3"])

    def cpi_numerator(self, econ_code: str, target_year: int) -> tuple[float, int]:
        """Find the most recent available CPI value at or before target_year."""
        for year in range(int(target_year), 1959, -1):
            col = str(year)
            if col in self.cpi_table.columns and econ_code in self.cpi_table.index:
                val = self.cpi_table.loc[econ_code, col]
                if not pd.isna(val):
                    return float(val), year
        return 1.0, int(target_year)

    def cpi_factor(self, econ_code: str, value_year: int, numerator_cpi: float) -> float:
        """Return inflation factor (numerator_cpi / cpi_at_value_year). Falls back to 1.0 if missing."""
        col = str(int(value_year))
        if econ_code in self.cpi_table.index and col in self.cpi_table.columns:
            denom = self.cpi_table.loc[econ_code, col]
            if not pd.isna(denom) and float(denom) != 0.0:
                return float(numerator_cpi) / float(denom)
        return 1.0

    def exchange_rate(
        self,
        econ_code: str,
        start_year: int,
        period: str = "5 years",
        metric: str = "Median",
    ) -> float:
        """Return rolling Mean or Median exchange rate (local currency per USD)."""
        if econ_code not in self.exchr_table.index:
            raise KeyError(f"Economy code '{econ_code}' not found in exchr.csv")

        period_val = EXCHR_PERIOD_MAP.get(period, 5)
        if period_val == "all":
            years = list(self.exchr_table.columns)
        else:
            start_valid = int(start_year)
            min_year = min(int(c) for c in self.exchr_table.columns if str(c).isdigit())
            while str(start_valid) not in self.exchr_table.columns and start_valid >= min_year:
                start_valid -= 1
            n_years = int(period_val)
            years = [
                str(yr)
                for yr in range(start_valid, start_valid - n_years, -1)
                if str(yr) in self.exchr_table.columns
            ]

        series = pd.to_numeric(self.exchr_table.loc[econ_code, years], errors="coerce").dropna()
        if series.empty:
            return 1.0
        if metric == "Mean":
            return float(series.mean())
        return float(series.median())

    def compute_real_adjusted_price(
        self,
        nominal_value: float | str,
        line_currency: str,
        value_year: int,
        adjustment_factor: float,
        base_country: str,
        base_year: int,
        currency_range: str = "5 years",
        currency_measure: str = "Median",
    ) -> tuple[float, float | str, float | str]:
        """Compute (currency_conversion_factor, real_value, real_adjusted_value).

        If nominal_value is a parameterized expression string (not a float), returns
        expression strings multiplied by the scalar conversion factor.
        """
        home_iso3 = self.country_to_iso3(base_country)
        home_exchr = self.exchange_rate(home_iso3, base_year, currency_range, currency_measure)
        line_exchr = self.exchange_rate(line_currency, base_year, currency_range, currency_measure)
        ccf = home_exchr / line_exchr if line_exchr != 0 else 1.0

        numr_cpi, _ = self.cpi_numerator(home_iso3, base_year)
        infl_factor = self.cpi_factor(line_currency, value_year, numr_cpi)
        af = float(adjustment_factor)

        if nominal_value == "" or nominal_value is None:
            return ccf, 0.0, 0.0

        try:
            nom_float = float(nominal_value)
            real_val = nom_float * ccf * infl_factor
            real_adj_val = real_val * af
            return ccf, real_val, real_adj_val
        except (ValueError, TypeError):
            expr_str = str(nominal_value).strip()
            real_expr = f"({expr_str})*{ccf * infl_factor}"
            real_adj_expr = f"({expr_str})*{ccf * infl_factor * af}"
            return ccf, real_expr, real_adj_expr

    # Set this to "<github-username>/<repo-name>" (e.g. "smiller/rubics-v2") once pushed to GitHub
    # so desktop users download pre-built CSVs in <1 second instead of querying live APIs.
    DEFAULT_GITHUB_REPO: str = "econ-RUBICS/RUBICS"
    DEFAULT_GITHUB_BRANCH: str = "main"

    OWID_CPI_CSV_URL: str = (
        "https://ourworldindata.org/grapher/consumer-price-index.csv"
        "?v=1&csvType=full&useColumnShortNames=false"
    )

    def _download_github_csv(
        self,
        filename: str,
        repo: str | None = None,
        branch: str | None = None,
        timeout: int = 30,
    ) -> bool:
        """Download a pre-built macro CSV from the project's GitHub repository."""
        target_repo = (repo or self.DEFAULT_GITHUB_REPO).strip()
        if not target_repo:
            return False
        target_branch = (branch or self.DEFAULT_GITHUB_BRANCH).strip() or "main"
        url = f"https://raw.githubusercontent.com/{target_repo}/{target_branch}/data/{filename}"
        resp = requests.get(url, headers={"User-Agent": "RUBICS-CBA/2.0"}, timeout=timeout)
        if resp.status_code != 200 or not resp.text.strip():
            return False
        out_path = self.data_dir / filename
        out_path.write_text(resp.text, encoding="utf-8")
        if filename == "cpi.csv":
            self.cpi_table = pd.read_csv(out_path, index_col="economy")
        elif filename == "exchr.csv":
            self.exchr_table = pd.read_csv(out_path, index_col="economy")
        return True

    def update_cpi_from_owid(self, timeout: int = 30) -> bool:
        """Fetch World Bank / IMF FP.CPI.TOTL (2010=100) via Our World in Data's fast CDN CSV."""
        resp = requests.get(
            self.OWID_CPI_CSV_URL,
            headers={"User-Agent": "Our World In Data data fetch/1.0"},
            timeout=timeout,
        )
        if resp.status_code != 200 or not resp.text.strip():
            return False
        from io import StringIO

        df = pd.read_csv(StringIO(resp.text))
        if "Code" not in df.columns or "Year" not in df.columns:
            return False
        value_col = [c for c in df.columns if c not in ("Entity", "Code", "Year")][0]
        df = df[df["Code"].notna() & (df["Code"].astype(str).str.len() == 3)]
        df["Year"] = df["Year"].astype(int).astype(str)
        pivoted = df.pivot_table(index="Code", columns="Year", values=value_col).rename_axis("economy")
        merged = self._merge_year_columns(self.cpi_table, pivoted)
        merged.to_csv(self.data_dir / "cpi.csv")
        self.cpi_table = pd.read_csv(self.data_dir / "cpi.csv", index_col="economy")
        return True

    @staticmethod
    def _fetch_worldbank_indicator(
        indicator: str,
        start_year: int,
        end_year: int,
        chunk_years: int = 3,
        timeout: int = 60,
    ) -> list[dict[str, object]]:
        """Fetch World Bank v2 indicator data in small year chunks to avoid API timeouts."""
        headers = {"User-Agent": "RUBICS-CBA/2.0"}
        all_rows: list[dict[str, object]] = []
        y0 = start_year
        while y0 <= end_year:
            y1 = min(y0 + chunk_years - 1, end_year)
            base = (
                f"https://api.worldbank.org/v2/country/all/indicator/{indicator}"
                f"?date={y0}:{y1}&format=json&per_page=1000"
            )
            page = 1
            while True:
                resp = requests.get(f"{base}&page={page}", headers=headers, timeout=timeout)
                resp.raise_for_status()
                raw_json = resp.json()
                if not isinstance(raw_json, list) or len(raw_json) < 2 or not raw_json[1]:
                    break
                all_rows.extend(raw_json[1])
                meta = raw_json[0] if isinstance(raw_json[0], dict) else {}
                total_pages = int(meta.get("pages", 1))
                if page >= total_pages:
                    break
                page += 1
            y0 = y1 + 1
        return all_rows

    @staticmethod
    def _merge_year_columns(existing: pd.DataFrame, updated: pd.DataFrame) -> pd.DataFrame:
        """Merge newly fetched year columns into an existing economy-indexed table."""
        if existing.empty:
            merged = updated.copy()
        else:
            merged = existing.copy()
            merged.columns = [str(c) for c in merged.columns]
            updated = updated.copy()
            updated.columns = [str(c) for c in updated.columns]
            all_idx = merged.index.union(updated.index)
            merged = merged.reindex(all_idx)
            for col in updated.columns:
                merged[col] = updated[col].reindex(all_idx)
        year_cols = sorted(merged.columns, key=lambda c: int(c) if str(c).isdigit() else 99999)
        merged = merged[year_cols]
        merged.index.name = "economy"
        return merged

    def update_cpi_from_worldbank(
        self,
        end_year: int | None = None,
        timeout: int = 60,
        full_refresh: bool = False,
        prefer_github: bool = True,
    ) -> bool:
        """Update cpi.csv from GitHub mirror (if configured), Our World in Data CDN, or World Bank API."""
        if prefer_github and not full_refresh and self.DEFAULT_GITHUB_REPO:
            try:
                if self._download_github_csv("cpi.csv", timeout=30):
                    return True
            except Exception:
                pass

        try:
            if self.update_cpi_from_owid(timeout=min(timeout, 30)):
                return True
        except Exception:
            pass

        year = end_year or dt.date.today().year
        existing_years = [int(c) for c in self.cpi_table.columns if str(c).isdigit()]
        start_year = 1960 if (full_refresh or not existing_years) else max(1960, max(existing_years) - 2)

        rows = self._fetch_worldbank_indicator("FP.CPI.TOTL", start_year, year, chunk_years=3, timeout=timeout)
        if not rows:
            return False
        df = pd.json_normalize(rows)
        df = df[df["countryiso3code"].notna() & (df["countryiso3code"] != "")]
        if df.empty:
            return False
        pivoted = df.pivot_table(index="countryiso3code", columns="date", values="value").rename_axis("economy")
        merged = self._merge_year_columns(pd.DataFrame() if full_refresh else self.cpi_table, pivoted)
        merged.to_csv(self.data_dir / "cpi.csv")
        self.cpi_table = pd.read_csv(self.data_dir / "cpi.csv", index_col="economy")
        return True

    def update_exchange_rates_from_worldbank(
        self,
        end_year: int | None = None,
        timeout: int = 60,
        full_refresh: bool = False,
        prefer_github: bool = True,
    ) -> bool:
        """Update exchr.csv from GitHub mirror (if configured) or World Bank API (DPANUSSPB / PA.NUS.FCRF)."""
        if prefer_github and not full_refresh and self.DEFAULT_GITHUB_REPO:
            try:
                if self._download_github_csv("exchr.csv", timeout=30):
                    return True
            except Exception:
                pass

        year = end_year or dt.date.today().year
        existing_years = [int(c) for c in self.exchr_table.columns if str(c).isdigit()]
        start_year = 1987 if (full_refresh or not existing_years) else max(1987, max(existing_years) - 2)

        rows: list[dict[str, object]] = []
        id_col = "country.id"
        for indicator, col_name in (("DPANUSSPB", "country.id"), ("PA.NUS.FCRF", "countryiso3code")):
            try:
                rows = self._fetch_worldbank_indicator(indicator, start_year, year, chunk_years=3, timeout=timeout)
                if rows:
                    id_col = col_name
                    break
            except Exception:
                continue

        if not rows:
            return False
        df = pd.json_normalize(rows)
        if df.empty or id_col not in df.columns:
            return False
        df = df[df[id_col].notna() & (df[id_col] != "")]
        pivoted = df.pivot_table(index=id_col, columns="date", values="value").rename_axis("economy")
        merged = self._merge_year_columns(pd.DataFrame() if full_refresh else self.exchr_table, pivoted)
        merged.to_csv(self.data_dir / "exchr.csv")
        self.exchr_table = pd.read_csv(self.data_dir / "exchr.csv", index_col="economy")
        return True
