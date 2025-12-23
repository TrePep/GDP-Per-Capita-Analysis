import pandas as pd
import numpy as np
from pathlib import Path



def _standardize_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(' ', '_').replace('-', '_') for c in df.columns]
    ren = {
        'country_name': 'country',
        'country/territory': 'country',
        'country_code': 'country_code',
        'iso3_code': 'country_code',
        'indicator': 'indicator_name',
        'indicator_code_': 'indicator_code',
        'ind_code': 'indicator_code',
        'year_': 'year',
    }
    df = df.rename(columns=ren)
    return df


def load_wgi_excel(xlsx_path: Path) -> pd.DataFrame:
    xls = pd.ExcelFile(xlsx_path)
    frames = []
    for sheet in xls.sheet_names:
        tmp = pd.read_excel(xlsx_path, sheet_name=sheet)
        tmp = _standardize_cols(tmp)
        frames.append(tmp)
    df = pd.concat(frames, ignore_index=True, sort=False)
    df = _standardize_cols(df)
    return df


def clean_wgi(df: pd.DataFrame) -> pd.DataFrame:

    cols = df.columns
    keep = []
    for c in ['country', 'country_code', 'indicator_name', 'indicator_code', 'year',
              'estimate', 'stderr', 'lower', 'upper', 'numsources', 'numsurveys']:
        if c in cols:
            keep.append(c)
    out = df[keep].copy()
    # Rename to canonical casing for downstream scripts
    rename_map = {
        'country': 'Country',
        'country_code': 'Country_Code',
        'indicator_name': 'Indicator',
        'indicator_code': 'Indicator_Code',
        'year': 'Year',
        'estimate': 'Estimate',
        'stderr': 'StdErr',
        'lower': 'Lower',
        'upper': 'Upper',
        'numsources': 'NumSources',
        'numsurveys': 'NumSurveys',
    }
    out = out.rename(columns=rename_map)
    # Drop obviously empty rows and impossible years
    if 'Year' in out.columns:
        out = out[pd.to_numeric(out['Year'], errors='coerce').notna()]
        out['Year'] = out['Year'].astype(int)
        out = out[(out['Year'] >= 1996) & (out['Year'] <= 2100)]
    # Trim strings
    for c in ['Country', 'Country_Code', 'Indicator', 'Indicator_Code']:
        if c in out.columns:
            out[c] = out[c].astype(str).str.strip()
    # Remove rows with missing essential fields
    essential = ['Country', 'Year']
    out = out.dropna(subset=[c for c in essential if c in out.columns])
    out = out.reset_index(drop=True)
    return out


def export_long_csv(df: pd.DataFrame, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)


def export_governance_average(df: pd.DataFrame, out_path: Path):
    # Compute mean of available indicator estimates per (Country, Year)
    if not {'Country', 'Year', 'Estimate'}.issubset(df.columns):
        return
    grp = df.groupby(['Country', 'Year'], as_index=False)['Estimate'].mean().rename(columns={'Estimate': 'Governance'})
    # Pivot to wide like other datasets: rows=Country, columns=Year, values=Governance
    wide = grp.pivot(index='Country', columns='Year', values='Governance').reset_index()
    # Sort columns with Country first then years
    cols = ['Country'] + sorted([c for c in wide.columns if c != 'Country'])
    wide = wide[cols]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wide.to_csv(out_path, index=False)


def main():
    root = Path(__file__).resolve().parents[1]
    # Default location based on this repo structure
    xlsx_default = root / 'MisformattedData' / 'wgidataset.xlsx'
    data_dir = root / 'Data'
    long_out = data_dir / 'WGI_long.csv'
    avg_out = data_dir / 'Governance.csv'

    xlsx_path = xlsx_default
    if not xlsx_path.exists():
        # Fallback: try root
        alt = root / 'wgidataset.xlsx'
        if alt.exists():
            xlsx_path = alt
        else:
            raise FileNotFoundError(f"Could not find WGI Excel at {xlsx_default} or {alt}")

    raw = load_wgi_excel(xlsx_path)
    cleaned = clean_wgi(raw)
    export_long_csv(cleaned, long_out)
    export_governance_average(cleaned, avg_out)
    print(f"Saved long format to: {long_out}")
    print(f"Saved governance average (wide) to: {avg_out}")


if __name__ == '__main__':
    main()
