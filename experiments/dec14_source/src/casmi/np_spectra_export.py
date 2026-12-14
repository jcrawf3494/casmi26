"""Extract labeled natural-product spectra from a mounted competition parquet."""

from collections import defaultdict
import math

import pyarrow.dataset as ds
import pyarrow.parquet as pq


REQUIRED = (
    "ingest_lib",
    "normalized_smiles",
    "precursor_mz",
    "adduct",
    "collision_energy_ev",
    "ms2_mzs",
    "ms2_normalized_intensities",
)
OPTIONAL = (
    "inchikey14",
    "inchikey",
    "molecular_formula",
    "spectrum_id",
    "ionization_mode",
    "instrument_type",
    "collision_energy_orig",
    "collision_energy_orig_units",
    "precursor_error_ppm",
)


def energy_signature(value):
    """Keep an acquisition with several energies distinct from a single-energy scan."""
    values = value if isinstance(value, (list, tuple)) else [value]
    return tuple(sorted({float(v) for v in values if v is not None and math.isfinite(float(v))}))


def export_panel(source, output, library, batch_rows):
    """Copy measured peaks and labels without loading the full table into RAM."""
    if source.resolve() == output.resolve():
        raise ValueError("The export path must differ from the source parquet")
    data = ds.dataset(source, format="parquet")
    missing = sorted(set(REQUIRED).difference(data.schema.names))
    if missing:
        raise ValueError(f"Expected competition train.parquet. Missing columns: {missing}")
    columns = [*REQUIRED, *(name for name in OPTIONAL if name in data.schema.names)]
    scanner = data.scanner(
        columns=columns,
        filter=ds.field("ingest_lib") == library,
        batch_size=batch_rows,
        batch_readahead=1,
        fragment_readahead=1,
        use_threads=False,
    )
    pending = output.with_suffix(".partial.parquet")
    views, adducts, polarities = defaultdict(set), defaultdict(set), defaultdict(set)
    spectra = 0
    rows_without_acquisition_metadata = 0
    labels = ["normalized_smiles", "adduct", "collision_energy_ev"]
    labels += [name for name in ("inchikey14", "ionization_mode") if name in columns]
    try:
        with pq.ParquetWriter(pending, scanner.projected_schema, compression="zstd") as writer:
            for batch in scanner.to_batches():
                if not batch.num_rows:
                    continue
                writer.write_batch(batch)
                spectra += batch.num_rows
                for row in batch.select(labels).to_pylist():
                    smiles = row["normalized_smiles"]
                    if not isinstance(smiles, str) or not smiles.strip():
                        raise ValueError(f"Missing structure label in {library}")
                    key = row.get("inchikey14") or smiles
                    seen_views = views[key]
                    adduct = row["adduct"]
                    energy = energy_signature(row["collision_energy_ev"])
                    if adduct:
                        adducts[key].add(adduct)
                        if energy:
                            seen_views.add((adduct, energy))
                    if not adduct or not energy:
                        rows_without_acquisition_metadata += 1
                    if row.get("ionization_mode"):
                        polarities[key].add(row["ionization_mode"].strip().lower())
        if not spectra:
            raise ValueError(f"No spectra found with ingest_lib={library!r}. Check the source file.")
        if pq.ParquetFile(pending).metadata.num_rows != spectra:
            raise ValueError("Export row-count check failed")
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
    return {
        "library": library,
        "source": str(source),
        "source_bytes": source.stat().st_size,
        "output": str(output),
        "output_bytes": output.stat().st_size,
        "columns": columns,
        "spectra": spectra,
        "source_label_groups": len(views),
        "label_groups_with_multiple_adducts": sum(len(group) >= 2 for group in adducts.values()),
        "label_groups_with_both_polarities": sum({"positive", "negative"} <= group for group in polarities.values()),
        "label_groups_with_multiple_complete_views": sum(len(group) >= 2 for group in views.values()),
        "rows_without_complete_view_metadata": rows_without_acquisition_metadata,
    }
