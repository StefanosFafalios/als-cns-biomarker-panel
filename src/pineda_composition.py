"""Non-neuronal cell-type composition in the Pineda 2024 cortex atlas (Step 41g).

Step 41 (`snrna_spinal_cord.py`) found fewer endothelial nuclei and pericytes in ALS
cervical spinal cord, on 8 ALS against 4 control donors. That is the study's central
vascular claim and 12 donors cannot carry it. This re-asks the composition question on
the Pineda atlas: 73 donors, two cortical regions, 229,722 nuclei, from the pseudobulk
cache that step 41f already built, so it reads no count matrices.

Two things this design buys that the spinal cohort could not:

  * power: 17 sporadic and 16 C9orf72 ALS against 16 pathologically normal donors, per
    region, instead of 8 against 4;
  * specificity: the same atlas holds sporadic and C9orf72 FTLD. If endothelium is
    depleted in ALS *and* FTLD the shift is general neurodegeneration, not ALS vascular
    pathology. Nothing else in the study can separate those.

What it cannot do: the atlas is cortex (BA4 motor, BA9 prefrontal), not spinal cord, so
this is a test of the same mechanism in another tissue, never a replication of step 41.

The denominator is all non-neuronal nuclei, because the cache holds no neuronal groups.
That is a feature here and must be read as one: neuron loss in ALS inflates every
remaining fraction when neurons are in the denominator, so a vascular fraction measured
against glia is the confound-free version of the question. It answers "is endothelium
depleted relative to glia", not "what share of all nuclei is endothelium".

Outputs: pineda_composition.csv, pineda_composition_statistics.txt
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR.parent))
sys.path.insert(0, str(SCRIPT_DIR))

from snrna_spinal_cord import _mwu  # noqa: E402  one definition of the composition test
from statsmodels.stats.multitest import multipletests  # noqa: E402

_CACHE = SCRIPT_DIR / "pineda_cortex_counts_pseudobulk.csv"
CONTROL = "PN"  # the atlas' pathologically normal donors
_DISEASE = ["SALS", "C9ALS", "SFTLD", "C9FTLD"]
# A donor x region with few non-neuronal nuclei gives a fraction that is mostly sampling
# noise. shortcut: a flat floor rather than a per-type power calculation; revisit if a
# cell type is dropped for want of donors.
MIN_TOTAL = 100
VASCULAR = ["Vasc.Endo", "Vasc.Mural.Pericyte"]


def fractions(cache: pd.DataFrame) -> pd.DataFrame:
    """Donor x region rows, one column per cell type: its share of that sample's non-neuronal nuclei.

    Missing cell types count as zero nuclei, not as missing data: the cache carries a row
    only where a library held that group, and a group absent from a sample is a group with
    no nuclei in it.

    Args:
        cache: the step 41f pseudobulk, with Donor, Region, Group, DGE_Group and n.

    Returns:
        A frame indexed by Donor and Region, with a Group column, one column per cell
        type holding its fraction, and n_total. Samples under `MIN_TOTAL` nuclei drop out.
    """
    counts = cache.pivot_table(index=["Donor", "Region", "Group"], columns="DGE_Group",
                               values="n", aggfunc="sum", fill_value=0.0)
    total = counts.sum(axis=1)
    frac = counts.div(total, axis=0)
    frac["n_total"] = total
    return frac[total >= MIN_TOTAL].reset_index()


def test(frac: pd.DataFrame, celltypes: list[str]) -> pd.DataFrame:
    """Each disease group against the controls, per region and cell type, MWU on donor fractions.

    Args:
        frac: the output of `fractions`.
        celltypes: the cell-type columns to test.

    Returns:
        One row per region x group x cell type, with both means, the ratio, p and a
        BH q computed across cell types within each region x group comparison.
    """
    rows = []
    for region, sub in frac.groupby("Region"):
        ctl = sub[sub.Group == CONTROL]
        for group in _DISEASE:
            dis = sub[sub.Group == group]
            block = []
            for ct in celltypes:
                a, c = dis[ct].to_numpy(), ctl[ct].to_numpy()
                block.append(dict(region=region, group=group, celltype=ct,
                                  n_disease=len(a), n_control=len(c),
                                  disease=a.mean(), control=c.mean(),
                                  ratio=a.mean() / c.mean() if c.mean() > 0 else np.nan,
                                  p=_mwu(a, c)))
            ok = [r for r in block if np.isfinite(r["p"])]
            if ok:
                for r, q in zip(ok, multipletests([r["p"] for r in ok], method="fdr_bh")[1], strict=True):
                    r["q"] = q
            rows += block
    return pd.DataFrame(rows)


def main() -> None:
    if not _CACHE.exists():
        print(f"{_CACHE.name} missing: run pineda_cortex_counts.py (step 41f) first")
        return
    cache = pd.read_csv(_CACHE)
    frac = fractions(cache)
    celltypes = [c for c in frac.columns if c.startswith(("Glia.", "Vasc."))]
    res = test(frac, celltypes)
    res.to_csv(SCRIPT_DIR / "pineda_composition.csv", index=False)

    donors = frac.groupby("Group").Donor.nunique()
    lines = [
        "Non-neuronal composition in the Pineda 2024 cortex atlas (Step 41g)",
        "=" * 78,
        f"Donor x region samples with >= {MIN_TOTAL} non-neuronal nuclei: {len(frac)}, "
        f"{frac.Donor.nunique()} donors, {int(frac.n_total.sum())} nuclei.",
        "Donors per group: " + ", ".join(f"{g} {n}" for g, n in donors.items()),
        "",
        "Fractions are of NON-NEURONAL nuclei: the cache holds no neuronal groups. This asks",
        "whether a cell type is depleted relative to glia, which is immune to neuron loss",
        "inflating the denominator. It is not the share of all nuclei.",
        "Cortex (BA4 motor, BA9 prefrontal), so this tests the step 41 spinal-cord mechanism",
        "in another tissue. It is not a replication of it.",
        "",
        f"Each group vs {CONTROL}, MWU on donor fractions, BH across cell types within a comparison.",
        f"{'region':<8}{'group':<8}{'cell type':<22}{'disease':>9}{'control':>9}{'ratio':>7}{'p':>9}{'q':>9}",
    ]
    for r in res.itertuples():
        q = f"{r.q:>9.3g}" if np.isfinite(getattr(r, "q", np.nan)) else f"{'na':>9}"
        lines.append(f"{r.region:<8}{r.group:<8}{r.celltype:<22}{r.disease:>9.4f}"
                     f"{r.control:>9.4f}{r.ratio:>7.2f}{r.p:>9.3g}" + q)

    lines += ["", "VASCULAR READING (the step 41 claim)"]
    for ct in VASCULAR:
        for region in sorted(frac.Region.unique()):
            sel = res[(res.celltype == ct) & (res.region == region)].set_index("group")
            als = [g for g in ("SALS", "C9ALS") if g in sel.index and sel.loc[g, "q"] < 0.05
                   and sel.loc[g, "ratio"] < 1]
            ftld = [g for g in ("SFTLD", "C9FTLD") if g in sel.index and sel.loc[g, "q"] < 0.05
                    and sel.loc[g, "ratio"] < 1]
            if als and ftld:
                verdict = f"depleted in ALS ({', '.join(als)}) AND FTLD ({', '.join(ftld)}): not ALS-specific"
            elif als:
                verdict = f"depleted in ALS only ({', '.join(als)}): ALS-specific"
            elif ftld:
                verdict = f"depleted in FTLD only ({', '.join(ftld)})"
            else:
                verdict = "no depletion at q < 0.05 in any group"
            lines.append(f"  {ct:<22}{region:<6}{verdict}")

    (SCRIPT_DIR / "pineda_composition_statistics.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
