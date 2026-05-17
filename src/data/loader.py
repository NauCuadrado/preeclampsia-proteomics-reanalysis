"""Data loading utilities for the Proteomic Models in Preeclampsia registry.

The raw Excel file contains four worksheets:
    - "Patient data Stanford"   : clinical variables, one row per patient.
    - "Patient data Detroit"    : clinical variables, one row per patient.
    - "Proteomic data Stanford" : protein header rows + one row per plasma sample.
    - "Proteomic data Detroit"  : protein header rows + one row per plasma sample.

This module turns those sheets into tidy ``pandas`` DataFrames suitable for
modeling, with a consistent schema across cohorts.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# --- Sheet names exactly as they appear in the Excel file ------------------
SHEET_PATIENT = {
    "stanford": "Patient data Stanford",
    "detroit":  "Patient data Detroit",
}
SHEET_PROTEOMIC = {
    "stanford": "Proteomic data Stanford",
    "detroit":  "Proteomic data Detroit",
}

# The proteomic sheets carry 6 header rows describing each protein (SomaId,
# Name, Target, UniProt, Gene ID, Gene Symbol). Sample rows start at row 9
# (1-indexed). Columns A, B, C hold patient ID, gestational age, and group;
# proteins start at column D.
PROTEIN_HEADER_ROWS = 6
SAMPLE_HEADER_ROW = 8  # 1-indexed; contains "ID", "GA", "Group"
N_META_COLS = 3        # ID, GA, Group


@dataclass(frozen=True)
class Cohort:
    """A single cohort's clinical and proteomic data."""

    name: str
    patients: pd.DataFrame     # one row per patient (clinical variables)
    samples: pd.DataFrame      # one row per plasma sample
    protein_meta: pd.DataFrame # one row per SOMAmer (annotation)

    def __repr__(self) -> str:
        return (
            f"Cohort(name={self.name!r}, "
            f"n_patients={len(self.patients)}, "
            f"n_samples={len(self.samples)}, "
            f"n_proteins={len(self.protein_meta)})"
        )


def _read_patient_sheet(path: Path, sheet: str) -> pd.DataFrame:
    """Read a 'Patient data ...' sheet and drop blank trailing rows."""
    df = pd.read_excel(path, sheet_name=sheet)
    df = df.dropna(subset=["ID"]).reset_index(drop=True)
    df["ID"] = df["ID"].astype(int)
    return df


def _read_proteomic_sheet(path: Path, sheet: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read a 'Proteomic data ...' sheet and split it into samples + metadata.

    Returns
    -------
    samples : DataFrame
        One row per plasma sample. Columns: ID, GA, Group, then one column
        per SOMAmer keyed by its SomaId.
    protein_meta : DataFrame
        One row per SOMAmer with the annotation block (Name, Target, UniProt,
        Gene ID, Gene Symbol). Indexed by SomaId.
    """
    # Read the whole sheet without a header so we can split it manually.
    raw = pd.read_excel(path, sheet_name=sheet, header=None)

    # --- Build the protein annotation table ---------------------------------
    # Rows 0..5 are the protein headers; column index 2 holds the row label
    # (e.g. 'SomaId', 'Name'); columns 3.. hold the values per protein.
    annotation_labels = raw.iloc[:PROTEIN_HEADER_ROWS, 2].tolist()
    annotation_values = raw.iloc[:PROTEIN_HEADER_ROWS, N_META_COLS:].values
    protein_meta = pd.DataFrame(
        annotation_values.T, columns=annotation_labels
    )
    protein_meta = protein_meta.set_index("SomaId")

    # --- Build the samples table -------------------------------------------
    sample_header = raw.iloc[SAMPLE_HEADER_ROW - 1, :N_META_COLS].tolist()
    proteins = protein_meta.index.tolist()
    columns = sample_header + proteins

    data = raw.iloc[SAMPLE_HEADER_ROW:, :].reset_index(drop=True)
    data.columns = columns
    data = data.dropna(subset=["ID"]).reset_index(drop=True)
    data["ID"] = data["ID"].astype(int)
    data["GA"] = data["GA"].astype(float)
    data["Group"] = data["Group"].astype(str)
    # Force protein columns to numeric (errors='coerce' turns any oddities
    # into NaN, which we will diagnose downstream).
    data[proteins] = data[proteins].apply(pd.to_numeric, errors="coerce")

    return data, protein_meta


def load_cohort(path: str | Path, cohort: str) -> Cohort:
    """Load a single cohort by name ('stanford' or 'detroit')."""
    path = Path(path)
    cohort = cohort.lower()
    if cohort not in SHEET_PATIENT:
        raise ValueError(f"Unknown cohort {cohort!r}. Use 'stanford' or 'detroit'.")

    patients = _read_patient_sheet(path, SHEET_PATIENT[cohort])
    samples, protein_meta = _read_proteomic_sheet(path, SHEET_PROTEOMIC[cohort])
    return Cohort(
        name=cohort,
        patients=patients,
        samples=samples,
        protein_meta=protein_meta,
    )


def load_all(path: str | Path) -> dict[str, Cohort]:
    """Load both cohorts and return them keyed by name."""
    return {name: load_cohort(path, name) for name in SHEET_PATIENT}


def common_proteins(cohorts: dict[str, Cohort]) -> list[str]:
    """Return the SomaIds present in *every* cohort, in stable order."""
    sets = [set(c.protein_meta.index) for c in cohorts.values()]
    common = set.intersection(*sets)
    # Preserve the order of the first cohort for reproducibility.
    first = next(iter(cohorts.values())).protein_meta.index
    return [s for s in first if s in common]
