"""exp_202: refill ranks 2-25 of the weak group with formula-constrained isomers (Author: J).

The scored 0.526 notebook answers 400 molecules and leaves 270 of them in its own weak group --
no library match at 0.825, the external library left rank 1 alone, positive spectra only. Every
board read this project has taken says ranks 2 to 25 of those lists are worth about 0.001, which
is another way of saying the answer is at rank 1 or nowhere. That makes 270 x 24 places the
cheapest thing on the board to spend: there is almost nothing in them to lose, and an answer put
anywhere in them earns between 0.04 and 0.5 on its molecule.

So: keep rank 1 exactly as the pipeline left it, and refill the 24 places below it with every
structure in the attached pool whose molecular formula matches one of the molecule's top formula
hypotheses, hedged across those hypotheses rather than staked on the first one.

What this can cost. Rank 1 is copied across untouched, so top-1 cannot move. An identity that the
old ranks 2-25 held and the flood does not is lost, and on a weak-group molecule that is worth at
most 1/2 and in practice about 0.001 by measurement. `keep` leaves that many of the old entries in
place directly below rank 1 when you want the trade bounded, and `report` counts the identities
that left so the exchange is visible rather than assumed.

Nothing here scores a spectrum. Ordering is whatever callable the caller passes -- the notebook's
own mass-accuracy, formula-consensus and natural-product terms are already computed by the time
this runs, and the six scorers are long finished, so the flood must live inside minutes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Sequence

MAX_GUESSES = 25


@dataclass
class FloodReport:
    """What the flood did, in totals and per molecule."""

    weak_molecules: int = 0
    flooded: int = 0
    skipped_no_formula: int = 0
    skipped_no_pool: int = 0
    entries_added: int = 0
    identities_dropped: int = 0
    lists_short: int = 0
    rank1_changed: int = 0
    by_hypothesis: dict[int, int] = field(default_factory=dict)
    per_molecule: dict[str, dict] = field(default_factory=dict)

    def as_dict(self) -> dict:
        out = {k: v for k, v in self.__dict__.items() if k != "per_molecule"}
        out["by_hypothesis"] = {str(k): v for k, v in sorted(self.by_hypothesis.items())}
        out["per_molecule"] = {k: v for k, v in sorted(self.per_molecule.items())}
        return out


def interleave(groups: Sequence[Sequence[str]]) -> list[str]:
    """Round-robin the groups, so hypothesis 2 gets places before hypothesis 1 runs out.

    A formula hypothesis that is wrong contributes nothing however many places it is given, so
    spreading the places is the hedge: with three hypotheses and one of them right, the right
    one still reaches a third of the depth.
    """
    out: list[str] = []
    depth = max((len(g) for g in groups), default=0)
    for i in range(depth):
        for g in groups:
            if i < len(g):
                out.append(g[i])
    return out


def flood_one(
    candidates: Sequence[str],
    hypotheses: Sequence[str],
    pool_for: Callable[[str], Sequence[str]],
    identity_of: Callable[[str], str | None],
    order_by: Callable[[str, str], float] | None = None,
    keep: int = 0,
    limit: int = MAX_GUESSES,
) -> tuple[list[str], dict]:
    """Return (new list, counts) for one weak molecule. Rank 1 is copied, never recomputed.

    `hypotheses` are formula strings, best first. `pool_for(formula)` returns the pool's
    structures for that formula. `order_by(molecule_smiles, candidate)` scores a candidate, higher
    first; without it the pool's own order is used. `keep` holds that many of the original entries
    below rank 1 before any flood candidate.
    """
    original = list(candidates)
    counts = {"added": 0, "dropped": 0, "by_hypothesis": {}, "kept": 0}
    if not original:
        return original, counts
    leader = original[0]
    new = [leader]
    seen = {k for k in (identity_of(leader),) if k is not None}

    for smiles in original[1:1 + max(0, int(keep))]:
        key = identity_of(smiles)
        if key is None or key in seen:
            continue
        seen.add(key)
        new.append(smiles)
        counts["kept"] += 1

    groups: list[list[str]] = []
    for index, formula in enumerate(hypotheses):
        group: list[str] = []
        for smiles in pool_for(formula):
            key = identity_of(smiles)
            if key is None or key in seen:
                continue
            group.append(smiles)
        if order_by is not None:
            group.sort(key=lambda s: -float(order_by(leader, s)))
        groups.append(group)
        counts["by_hypothesis"][index] = len(group)

    for smiles in interleave(groups):
        if len(new) >= limit:
            break
        key = identity_of(smiles)
        if key is None or key in seen:
            continue
        seen.add(key)
        new.append(smiles)
        counts["added"] += 1

    # Anything still empty goes back to the entries the pipeline had there.
    for smiles in original[1:]:
        if len(new) >= limit:
            break
        key = identity_of(smiles)
        if key is None or key in seen:
            continue
        seen.add(key)
        new.append(smiles)

    old_keys = {k for k in (identity_of(s) for s in original[:limit]) if k is not None}
    counts["dropped"] = len(old_keys - seen)
    return new, counts


def flood(
    lists: Mapping[str, Sequence[str]],
    weak_ids: Iterable[str],
    hypotheses: Mapping[str, Sequence[str]],
    pool_for: Callable[[str], Sequence[str]],
    identity_of: Callable[[str], str | None],
    order_by: Callable[[str, str], float] | None = None,
    keep: int = 0,
    limit: int = MAX_GUESSES,
) -> tuple[dict[str, list[str]], FloodReport]:
    """Flood every weak molecule's tail; everything else is copied through untouched."""
    weak = {str(m) for m in weak_ids}
    report = FloodReport(weak_molecules=len(weak))
    out: dict[str, list[str]] = {}
    for mol_id, candidates in lists.items():
        original = list(candidates)
        if mol_id not in weak:
            out[mol_id] = original
            continue
        formulas = [f for f in hypotheses.get(mol_id, ()) if f]
        if not formulas:
            out[mol_id] = original
            report.skipped_no_formula += 1
            continue
        new, counts = flood_one(original, formulas, pool_for, identity_of,
                                order_by, keep, limit)
        if counts["added"] == 0:
            out[mol_id] = original
            report.skipped_no_pool += 1
            continue
        out[mol_id] = new
        report.flooded += 1
        report.entries_added += counts["added"]
        report.identities_dropped += counts["dropped"]
        report.lists_short += int(len(new) < limit)
        report.rank1_changed += int(new[0] != original[0])
        for index, size in counts["by_hypothesis"].items():
            report.by_hypothesis[index] = report.by_hypothesis.get(index, 0) + size
        report.per_molecule[mol_id] = {
            "added": counts["added"],
            "kept": counts["kept"],
            "dropped": counts["dropped"],
            "length": len(new),
        }
    return out, report


def check_leaders_intact(
    before: Mapping[str, Sequence[str]],
    after: Mapping[str, Sequence[str]],
    identity_of: Callable[[str], str | None],
    limit: int = MAX_GUESSES,
) -> None:
    """Raise unless every list still leads with the same structure and is a valid answer row."""
    assert list(before) == list(after), "molecule set or order changed"
    for mol_id in before:
        old, new = list(before[mol_id]), list(after[mol_id])
        assert new and new[0] == old[0], f"{mol_id}: rank 1 changed"
        assert 1 <= len(new) <= limit, f"{mol_id}: {len(new)} entries"
        assert len(new) >= min(len(old), limit), f"{mol_id}: list got shorter"
        keys = [identity_of(s) for s in new]
        assert all(k is not None for k in keys), f"{mol_id}: unparseable SMILES"
        assert len(set(keys)) == len(keys), f"{mol_id}: duplicate metric identity"


# ── Coverage portfolio ───────────────────────────────────────────────────────────────────────
# The flood above spends the 24 places on one kind of candidate. The portfolio spends them on
# every independent kind at once, because the question those places answer is not "which isomer
# of the leading formula is best" but "is the answer anywhere in this list at all".
#
# A stream is one named, already-ordered supply of structures: the pool's isomers of formula
# hypothesis 1, the pool's isomers of hypothesis 2, the generator's proposals, the analogues of a
# library neighbour, whatever else the notebook has by then. Interleaving the streams means a
# stream that is wrong -- the formula is off, the generator missed -- costs the list a share of
# its depth rather than all of it. A stream that is right still reaches rank 2 or 3.
#
# The metric reads InChIKey14, which drops stereochemistry and canonicalizes the tautomer, so a
# place is spent on a skeleton and never on a second spelling of one already listed.


@dataclass
class PortfolioReport:
    """What the portfolio put in the tails, per stream and in total."""

    weak_molecules: int = 0
    filled: int = 0
    skipped_no_streams: int = 0
    entries_added: int = 0
    identities_dropped: int = 0
    lists_short: int = 0
    rank1_changed: int = 0
    by_stream: dict[str, int] = field(default_factory=dict)
    offered_by_stream: dict[str, int] = field(default_factory=dict)
    per_molecule: dict[str, dict] = field(default_factory=dict)

    def as_dict(self) -> dict:
        out = {k: v for k, v in self.__dict__.items() if k != "per_molecule"}
        out["by_stream"] = dict(sorted(self.by_stream.items()))
        out["offered_by_stream"] = dict(sorted(self.offered_by_stream.items()))
        out["per_molecule"] = {k: v for k, v in sorted(self.per_molecule.items())}
        return out


def portfolio_one(
    candidates: Sequence[str],
    streams: Sequence[tuple[str, Sequence[str]]],
    identity_of: Callable[[str], str | None],
    keep: int = 0,
    limit: int = MAX_GUESSES,
) -> tuple[list[str], dict]:
    """Return (new list, counts) with rank 1 copied and the tail drawn across every stream.

    `streams` is [(name, ordered structures)], best stream first; order inside a stream is the
    caller's. `keep` holds that many original entries directly below rank 1.
    """
    original = list(candidates)
    counts: dict = {"added": 0, "kept": 0, "dropped": 0, "by_stream": {}, "offered": {}}
    if not original:
        return original, counts
    leader = original[0]
    new = [leader]
    seen = {k for k in (identity_of(leader),) if k is not None}

    for smiles in original[1:1 + max(0, int(keep))]:
        key = identity_of(smiles)
        if key is None or key in seen:
            continue
        seen.add(key)
        new.append(smiles)
        counts["kept"] += 1

    names = [name for name, _ in streams]
    for name, values in streams:
        counts["offered"][name] = len(values)
    order: list[tuple[str, str]] = []
    depth = max((len(v) for _, v in streams), default=0)
    for i in range(depth):
        for name, values in streams:
            if i < len(values):
                order.append((name, values[i]))

    for name, smiles in order:
        if len(new) >= limit:
            break
        key = identity_of(smiles)
        if key is None or key in seen:
            continue
        seen.add(key)
        new.append(smiles)
        counts["added"] += 1
        counts["by_stream"][name] = counts["by_stream"].get(name, 0) + 1

    for smiles in original[1:]:
        if len(new) >= limit:
            break
        key = identity_of(smiles)
        if key is None or key in seen:
            continue
        seen.add(key)
        new.append(smiles)

    old_keys = {k for k in (identity_of(s) for s in original[:limit]) if k is not None}
    counts["dropped"] = len(old_keys - seen)
    counts["by_stream"] = {n: counts["by_stream"].get(n, 0) for n in names}
    return new, counts


def portfolio(
    lists: Mapping[str, Sequence[str]],
    weak_ids: Iterable[str],
    streams_for: Callable[[str], Sequence[tuple[str, Sequence[str]]]],
    identity_of: Callable[[str], str | None],
    keep: int = 0,
    limit: int = MAX_GUESSES,
) -> tuple[dict[str, list[str]], PortfolioReport]:
    """Fill every weak molecule's tail from its streams; everything else is copied through."""
    weak = {str(m) for m in weak_ids}
    report = PortfolioReport(weak_molecules=len(weak))
    out: dict[str, list[str]] = {}
    for mol_id, candidates in lists.items():
        original = list(candidates)
        if mol_id not in weak:
            out[mol_id] = original
            continue
        streams = [(str(n), list(v)) for n, v in streams_for(mol_id) if len(v)]
        if not streams:
            out[mol_id] = original
            report.skipped_no_streams += 1
            continue
        new, counts = portfolio_one(original, streams, identity_of, keep, limit)
        for name, size in counts["offered"].items():
            report.offered_by_stream[name] = report.offered_by_stream.get(name, 0) + size
        if counts["added"] == 0:
            out[mol_id] = original
            report.skipped_no_streams += 1
            continue
        out[mol_id] = new
        report.filled += 1
        report.entries_added += counts["added"]
        report.identities_dropped += counts["dropped"]
        report.lists_short += int(len(new) < limit)
        report.rank1_changed += int(new[0] != original[0])
        for name, size in counts["by_stream"].items():
            report.by_stream[name] = report.by_stream.get(name, 0) + size
        report.per_molecule[mol_id] = {
            "added": counts["added"],
            "kept": counts["kept"],
            "dropped": counts["dropped"],
            "length": len(new),
            "by_stream": {n: c for n, c in counts["by_stream"].items() if c},
        }
    return out, report


# ── Runtime helpers for the notebook cell ────────────────────────────────────────────────────
# The notebook is a thin orchestrator (rules.md), so the pool discovery, the formula hypotheses
# and the atomic write live here and the cell only wires them together.


def formula_of(smiles: str) -> str | None:
    """Molecular formula of a SMILES with stereochemistry removed, or None if it will not parse."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    try:
        return str(CalcMolFormula(mol))
    except Exception:
        return None


def formula_hypotheses(candidates: Sequence[str], top_n: int = 5,
                       formula: Callable[[str], str | None] | None = None) -> list[str]:
    """The list's own formula consensus: distinct formulas among the first `top_n` entries.

    The leader's own formula always comes first -- rank 1 is the pipeline's single best guess and
    its formula is the likeliest to be right, so it should never be placed behind a formula that
    merely has more votes further down. The rest follow by how many of those entries carry them,
    ties by first appearance, so a genuine second opinion in the top five still earns a share of
    the tail without taking the front of it.
    """
    formula = formula or formula_of
    counts: dict[str, int] = {}
    order: list[str] = []
    for smiles in list(candidates)[:max(1, int(top_n))]:
        value = formula(smiles)
        if not value:
            continue
        if value not in counts:
            counts[value] = 0
            order.append(value)
        counts[value] += 1
    if not order:
        return []
    leader = order[0]
    rest = sorted(order[1:], key=lambda f: (-counts[f], order.index(f)))
    return [leader] + rest


def load_formula_pool(paths: Iterable[str], smiles_column: str = "smiles",
                      formula_column: str = "formula",
                      mass_column: str | None = None) -> dict[str, list[str]]:
    """formula -> structures, read from parquet files that already carry a formula column.

    Files are read in the order given and a structure seen in an earlier file keeps its place, so
    the caller controls which source leads. Rows without a formula or a SMILES are skipped.
    """
    import pandas as pd

    pool: dict[str, list[str]] = {}
    seen: set[str] = set()
    for path in paths:
        columns = [smiles_column, formula_column] + ([mass_column] if mass_column else [])
        frame = pd.read_parquet(path, columns=columns)
        for row in frame.itertuples(index=False):
            smiles = str(getattr(row, smiles_column) or "").strip()
            value = str(getattr(row, formula_column) or "").strip()
            if not smiles or not value or smiles in seen:
                continue
            seen.add(smiles)
            pool.setdefault(value, []).append(smiles)
    return pool


def discover_formula_pools(root: str = "/kaggle/input",
                           smiles_column: str = "smiles",
                           formula_column: str = "formula") -> list[str]:
    """Parquet files under `root` that carry both a SMILES and a formula column, largest first.

    Nothing is downloaded and nothing is written: the submission path has no internet, so the
    pool is whatever the notebook already has attached.
    """
    import glob
    import os

    import pyarrow.parquet as pq

    found: list[tuple[int, str]] = []
    for path in glob.glob(os.path.join(root, "**", "*.parquet"), recursive=True):
        try:
            names = set(pq.ParquetFile(path).schema_arrow.names)
        except Exception:
            continue
        if smiles_column in names and formula_column in names:
            try:
                found.append((os.path.getsize(path), path))
            except OSError:
                continue
    return [path for _, path in sorted(found, reverse=True)]


def write_atomic(frame, path: str) -> None:
    """Replace `path` with `frame` only once the whole file is on disk."""
    import os

    temporary = f"{path}.exp202"
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def discover_structure_pools(root: str = "/kaggle/input",
                             smiles_column: str = "smiles") -> list[str]:
    """Parquet files under `root` that carry a SMILES column, largest first."""
    import glob
    import os

    import pyarrow.parquet as pq

    found: list[tuple[int, str]] = []
    for path in glob.glob(os.path.join(root, "**", "*.parquet"), recursive=True):
        try:
            names = set(pq.ParquetFile(path).schema_arrow.names)
        except Exception:
            continue
        if smiles_column in names:
            try:
                found.append((os.path.getsize(path), path))
            except OSError:
                continue
    return [path for _, path in sorted(found, reverse=True)]


def index_by_formula(paths: Iterable[str], wanted: Iterable[str] | None = None,
                     smiles_column: str = "smiles", max_rows: int = 2_000_000,
                     formula: Callable[[str], str | None] | None = None) -> dict[str, list[str]]:
    """formula -> structures, computed with RDKit for pools that carry no formula column.

    `wanted` restricts the index to those formulas, which is what makes this affordable: the
    formula of a SMILES is cheap but 700,000 of them are not free, and the tails only ever ask
    about a few hundred formulas. Rows are read in file order and the first spelling of a
    structure wins, so pass the natural-product pool first.
    """
    import pandas as pd

    formula = formula or formula_of
    keep = {str(f) for f in wanted} if wanted is not None else None
    pool: dict[str, list[str]] = {}
    seen: set[str] = set()
    rows = 0
    for path in paths:
        frame = pd.read_parquet(path, columns=[smiles_column])
        for value in frame[smiles_column]:
            if rows >= max_rows:
                return pool
            rows += 1
            smiles = str(value or "").strip()
            if not smiles or smiles in seen:
                continue
            seen.add(smiles)
            found = formula(smiles)
            if not found or (keep is not None and found not in keep):
                continue
            pool.setdefault(found, []).append(smiles)
    return pool


def similarity_to(leader: str, radius: int = 2, bits: int = 2048):
    """A Tanimoto-to-the-leader scorer for ordering inside a stream, or None if it will not parse.

    Within one formula every isomer has the same mass, so mass accuracy says nothing and the order
    would otherwise be arbitrary. The leader is the pipeline's single best guess and it is the one
    thing in the list that every spectral stage has already weighed, so when it is wrong the answer
    is more often a near relative of it than a stranger -- same formula, similar skeleton. That
    makes Tanimoto to the leader a real prior and a cheap one, with no model and no spectra.

    It is a prior, not evidence: when the leader is wrong because the pipeline fixed on the wrong
    chemistry outright, this orders the tail badly. Spreading the places across formula hypotheses
    is what bounds that, and `order_by=None` turns it off.

    Morgan fingerprints are the carve-out named in rules.md §0.9; nothing here is a digest of a
    file, an artifact or a run.
    """
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits)
    reference = Chem.MolFromSmiles(str(leader))
    if reference is None:
        return None
    reference_fp = generator.GetFingerprint(reference)

    def score(_leader: str, candidate: str) -> float:
        mol = Chem.MolFromSmiles(str(candidate))
        if mol is None:
            return -1.0
        return float(DataStructs.TanimotoSimilarity(reference_fp,
                                                    generator.GetFingerprint(mol)))

    return score


def order_streams(leader: str, streams: Sequence[tuple[str, Sequence[str]]],
                  order_by: Callable[[str, str], float] | None = None,
                  cap: int | None = None) -> list[tuple[str, list[str]]]:
    """Sort each stream best first by `order_by`, keeping at most `cap` of each.

    With `order_by` None the streams keep their own order, which is source priority.
    """
    out: list[tuple[str, list[str]]] = []
    for name, values in streams:
        items = list(values)
        if order_by is not None and items:
            items.sort(key=lambda s: -float(order_by(leader, s)))
        out.append((name, items[:cap] if cap else items))
    return out
