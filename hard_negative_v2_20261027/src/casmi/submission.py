"""Submission building + validation (see .claude/skills/kaggle-submission)."""
from __future__ import annotations
import pandas as pd
from .metric import dedupe_candidates, smiles_to_inchikey14, MAX_GUESSES


def build(predictions: dict[str, list[str]], out_path: str) -> pd.DataFrame:
    rows = [
        {"molecule_id": mid, "smiles": ";".join(dedupe_candidates(smis))}
        for mid, smis in predictions.items()
    ]
    df = pd.DataFrame(rows, columns=["molecule_id", "smiles"])
    df.to_csv(out_path, index=False)
    return df


def validate(path: str, expected_ids: set[str]) -> None:
    df = pd.read_csv(path)
    assert list(df.columns) == ["molecule_id", "smiles"], f"bad columns: {df.columns}"
    assert not df.isnull().any().any(), "nulls present"
    assert df.molecule_id.is_unique, "duplicate molecule_id"
    assert set(df.molecule_id) == expected_ids, "molecule_id set mismatch"
    for _, row in df.iterrows():
        guesses = row.smiles.split(";")
        assert 1 <= len(guesses) <= MAX_GUESSES, f"{row.molecule_id}: {len(guesses)} guesses"
        keys = [smiles_to_inchikey14(s) for s in guesses]
        assert all(k is not None for k in keys), f"{row.molecule_id}: unparseable SMILES"
        assert len(keys) == len(set(keys)), f"{row.molecule_id}: InChIKey14 duplicates waste slots"
    n_full = (df.smiles.str.count(";") + 1 == MAX_GUESSES).sum()
    print(f"OK: {len(df)} molecules, {n_full} with all {MAX_GUESSES} slots filled")
