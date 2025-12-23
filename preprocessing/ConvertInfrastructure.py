from __future__ import annotations
import csv
import os
from pathlib import Path
from typing import List, Dict

import pandas as pd
try:
    from unidecode import unidecode
except ImportError: 
    def unidecode(x: str) -> str:
        return x

ROOT = Path(__file__).resolve().parents[1]  
DATA_DIR = ROOT / "Data"
MIS_DIR = ROOT / "MisformattedData"

SOURCE_FILENAME = "OECD.ITF,DSD_INFRINV@DF_INFRINV,1.0+.A.MNT+INV.EUR.AIR+MAR+MOTORWAYS+IWW+ROAD+RAIL.V.csv"
SOURCE_PATH = MIS_DIR / SOURCE_FILENAME

LONG_OUT = DATA_DIR / "infrastructure_spending_long.csv"
WIDE_OUT = DATA_DIR / "infrastructure_spending_wide.csv"
PCT_GDP_OUT = DATA_DIR / "infrastructure_spending_pct_gdp.csv"
GDP_PATH = DATA_DIR / "GDP.csv"

STATUS_DROP = {"M"}  # Missing value statuses to exclude
STATUS_KEEP = {"", "E", "P"}  # Blank, Estimated, Provisional


def normalize_country(name: str) -> str:
    if not name:
        return name
    n = unidecode(name).strip()
    replacements = {
        "Turkiye": "Turkiye",  # ensure diacritics removed
        "Cote d'Ivoire": "Cote d'Ivoire",  # keep as-is (already matches)
    }
    return replacements.get(n, n)


def parse_infrastructure_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Source infrastructure file not found: {path}")

    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        wanted = [
            "REF_AREA",
            "Reference area",
            "MEASURE",
            "TRANSPORT_MODE",
            "TIME_PERIOD",
            "OBS_VALUE",
            "OBS_STATUS",
            "UNIT_MULT",
        ]
        idx_map: Dict[str, int] = {}
        for i, col in enumerate(header):
            if col in wanted and col not in idx_map:
                idx_map[col] = i

        missing = [w for w in wanted if w not in idx_map]
        if missing:
            raise ValueError(f"Could not locate required columns in header: {missing}")

        records: List[Dict[str, str]] = []
        non_numeric = 0
        total_rows = 0
        for row in reader:
            total_rows += 1
            if not row or row[0] != "DATAFLOW":
                continue
            status = row[idx_map["OBS_STATUS"]].strip()
            if status in STATUS_DROP:
                continue
            if status not in STATUS_KEEP:
                pass
            obs_val_raw = row[idx_map["OBS_VALUE"]].strip()
            if obs_val_raw == "":
                continue  # empty numeric value
            try:
                obs_val = float(obs_val_raw)
            except ValueError:
                non_numeric += 1
                continue
            unit_mult_raw = row[idx_map["UNIT_MULT"]].strip()
            try:
                unit_mult = int(unit_mult_raw) if unit_mult_raw else 0
            except ValueError:
                unit_mult = 0
            scaled_val = obs_val * (10 ** unit_mult)
            rec = {
                "country_code": row[idx_map["REF_AREA"]].strip(),
                "country_name_raw": row[idx_map["Reference area"]].strip(),
                "measure": row[idx_map["MEASURE"]].strip(),  # INV or MNT
                "mode": row[idx_map["TRANSPORT_MODE"]].strip(),
                "year": row[idx_map["TIME_PERIOD"]].strip(),
                "status": status,
                "value_eur": scaled_val,
            }
            records.append(rec)

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError("Parsed infrastructure DataFrame is empty – check filtering logic or source file.")

    df = df[df["year"].str.match(r"^\d{4}$")].copy()
    df["year"] = df["year"].astype(int)
    df["country"] = df["country_name_raw"].map(normalize_country)
    df = (
        df.groupby(["country", "country_code", "year", "measure", "mode"], as_index=False)["value_eur"].sum()
    )
    return df


def reshape_to_wide(long_df: pd.DataFrame) -> pd.DataFrame:
    long_df["measure_mode"] = long_df["measure"].str.lower() + "_" + long_df["mode"].str.lower()
    wide = long_df.pivot_table(
        index=["country", "year"], values="value_eur", columns="measure_mode", aggfunc="sum"
    ).reset_index()

    # Totals
    inv_cols = [c for c in wide.columns if c.startswith("inv_")]
    mnt_cols = [c for c in wide.columns if c.startswith("mnt_")]
    wide["investment_total_eur"] = wide[inv_cols].sum(axis=1) if inv_cols else 0.0
    wide["maintenance_total_eur"] = wide[mnt_cols].sum(axis=1) if mnt_cols else 0.0
    wide["total_infra_spending_eur"] = wide["investment_total_eur"] + wide["maintenance_total_eur"]
    return wide


def load_gdp(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"GDP file not found: {path}")
    gdp_wide = pd.read_csv(path)

    year_cols = [c for c in gdp_wide.columns if c.isdigit()]
    gdp_long = gdp_wide.melt(id_vars=["Country"], value_vars=year_cols, var_name="year", value_name="gdp")
    gdp_long["year"] = gdp_long["year"].astype(int)

    gdp_long = gdp_long.dropna(subset=["gdp"]).copy()

    gdp_long["country"] = gdp_long["Country"].map(normalize_country)
    return gdp_long


def compute_pct_gdp(wide_df: pd.DataFrame, gdp_long: pd.DataFrame) -> pd.DataFrame:
    merged = wide_df.merge(gdp_long[["country", "year", "gdp"]], on=["country", "year"], how="left")
    merged["pct_gdp_infra_spending"] = (merged["total_infra_spending_eur"] / merged["gdp"]) * 100.0
    return merged


def main():
    print("Parsing infrastructure spending raw CSV...")
    infra_long = parse_infrastructure_csv(SOURCE_PATH)
    print(f"Parsed {len(infra_long)} country-year-measure-mode rows.")

    infra_long_sorted = infra_long.sort_values(["country", "year", "measure", "mode"])\
        [["country", "country_code", "year", "measure", "mode", "value_eur"]]

    infra_wide = reshape_to_wide(infra_long_sorted)
    print(f"Wide shape: {infra_wide.shape}")

    gdp_long = load_gdp(GDP_PATH)
    infra_pct = compute_pct_gdp(infra_wide, gdp_long)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    infra_long_sorted.to_csv(LONG_OUT, index=False)
    infra_wide.to_csv(WIDE_OUT, index=False)
    infra_pct.to_csv(PCT_GDP_OUT, index=False)
    print(f"Saved long format to: {LONG_OUT}")
    print(f"Saved wide format to: {WIDE_OUT}")
    print(f"Saved percent GDP file to: {PCT_GDP_OUT}")

    print("Top 10 rows (wide):")
    print(infra_wide.head(10))
    print("Non-null pct_gdp sample:")
    print(infra_pct[~infra_pct["pct_gdp_infra_spending"].isna()].head(10))


if __name__ == "__main__":
    main()
