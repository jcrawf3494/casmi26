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
