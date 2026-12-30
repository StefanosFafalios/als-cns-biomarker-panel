"""Which perturbagens reverse the whole ALS CNS signature? (Step B of research_plan.md)

``cmap_direction_screen.py`` (step 07d) asks which compounds move the few critical-panel genes
with a confirmed per-cell change. Only one gene currently qualifies, so that screen tests 5,425
compounds against a single gene and finds nothing. This asks the same question of the disease
signature as a whole, which is what a connectivity screen is designed for.

Signature: the random-effects meta-analysis over nine donor-level units
(``multicohort_meta_analysis.csv``, step 42), which is the study's most replicated statement of
direction. Genes with q < 0.05 are ranked by Hedges' g and the strongest ``N_PER_SIDE`` in each
direction are taken, restricted to genes LINCS measures. Mitochondrially encoded genes (``MT-``)
are dropped: they dominate the down side, they are in the contamination pool the discovery
pre-filter already removes, and in post-mortem tissue they track RNA quality as much as biology.

Known ALS genes are deliberately kept. The point here is to reverse disease biology, not to claim
novelty, and removing the best-established disease genes would weaken the very signature the
screen depends on.

Score per perturbagen, against its own up and down consensus sets::

    reversal  = |pert_down & disease_up| + |pert_up & disease_down|
    aggravate = |pert_up   & disease_up| + |pert_down & disease_down|
    score     = reversal - aggravate

A positive score means the perturbagen pushes the signature back towards control. The null draws
gene sets of the same two sizes from the genes the meta-analysis measured and LINCS covers, so a
compound must beat gene sets of equal size from the same candidate pool, not an arbitrary
universe. p = (r + 1) / (B + 1) as elsewhere in this study, then BH within each library and tail.

A CRISPR knockout that reverses the signature names a target whose inhibition might do the same.
Blood-brain-barrier penetrance is not screened here, because no offline source for it exists in
this project; it has to be checked by hand for anything taken forward.

Outputs ``cmap_signature_reversal.csv`` and ``cmap_signature_reversal_statistics.txt``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

SCRIPT_DIR = Path(__file__).parent
ALS_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(ALS_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from cmap_direction_screen import _consensus  # noqa: E402
from core_gene_covariates import core_genes  # noqa: E402

META_CSV = SCRIPT_DIR / "multicohort_meta_analysis.csv"
LODO_TXT = SCRIPT_DIR / "lodo_trim_statistics.txt"
OUT_CSV = SCRIPT_DIR / "cmap_signature_reversal.csv"
OUT_TXT = SCRIPT_DIR / "cmap_signature_reversal_statistics.txt"

LIBRARIES = ("LINCS_L1000_Chem_Pert_Consensus_Sigs", "LINCS_L1000_CRISPR_KO_Consensus_Sigs")
N_PER_SIDE = 150
MAX_Q = 0.05
N_PERM = 1000
RANDOM_STATE = 42
TOP_N = 20


def score_sets(
    up: dict[str, set[str]], down: dict[str, set[str]]
) -> tuple[list[str], dict[str, int], np.ndarray, np.ndarray]:
    """Index the perturbagens and their gene sets as two membership matrices.

    Args:
        up: Perturbagen name to its up gene set.
        down: Perturbagen name to its down gene set.

    Returns:
        ``(names, gene_index, m_up, m_down)``; the matrices are (n_perturbagens, n_genes) uint8.
    """
    names = sorted(set(up) & set(down))
    genes = sorted({g for n in names for g in up[n] | down[n]})
    gene_index = {g: i for i, g in enumerate(genes)}
    m_up = np.zeros((len(names), len(genes)), dtype=np.uint8)
    m_down = np.zeros_like(m_up)
    for row, name in enumerate(names):
        m_up[row, [gene_index[g] for g in up[name]]] = 1
        m_down[row, [gene_index[g] for g in down[name]]] = 1
    return names, gene_index, m_up, m_down


def score(
    m_up: np.ndarray, m_down: np.ndarray, sig_up: np.ndarray, sig_down: np.ndarray
) -> np.ndarray:
    """Reversal minus aggravation, per perturbagen, for one disease signature."""
    reversal = m_down[:, sig_up].sum(axis=1, dtype=np.int32) + m_up[:, sig_down].sum(
        axis=1, dtype=np.int32
    )
    aggravate = m_up[:, sig_up].sum(axis=1, dtype=np.int32) + m_down[:, sig_down].sum(
        axis=1, dtype=np.int32
    )
    return reversal - aggravate


def screen(
    m_up: np.ndarray,
    m_down: np.ndarray,
    sig_up: np.ndarray,
    sig_down: np.ndarray,
    pool: np.ndarray,
    n_perm: int = N_PERM,
    seed: int = RANDOM_STATE,
) -> dict[str, np.ndarray]:
    """Observed scores and empirical p-values for both tails, against size-matched gene sets."""
    observed = score(m_up, m_down, sig_up, sig_down)
    rng = np.random.default_rng(seed)
    n_sig = sig_up.size + sig_down.size
    at_least = np.zeros(observed.size, dtype=np.int64)
    at_most = np.zeros_like(at_least)
    for _ in range(n_perm):
        drawn = rng.choice(pool, size=n_sig, replace=False)
        null = score(m_up, m_down, drawn[: sig_up.size], drawn[sig_up.size :])
        at_least += null >= observed
        at_most += null <= observed
    return dict(
        score=observed,
        p_reverse=(at_least + 1) / (n_perm + 1),
        p_aggravate=(at_most + 1) / (n_perm + 1),
    )


def signature(gene_index: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Disease up and down index arrays, the null pool, and how many genes LINCS covers."""
    meta = pd.read_csv(META_CSV)
    meta = meta[meta.gene.isin(gene_index)]
    pool = np.array(sorted(gene_index[g] for g in meta.gene), dtype=np.int64)
    strong = meta[(meta.q < MAX_Q) & ~meta.gene.str.startswith("MT-")]
    up = strong.nlargest(N_PER_SIDE, "g")
    down = strong.nsmallest(N_PER_SIDE, "g")
    to_idx = np.vectorize(gene_index.__getitem__, otypes=[np.int64])
    return to_idx(up.gene.to_numpy()), to_idx(down.gene.to_numpy()), pool, len(meta)


def main() -> None:
    """Screen every library against the meta-analysis signature and write the outputs."""
    frames, report = [], []
    core = set(core_genes(LODO_TXT.read_text()))
    for library in LIBRARIES:
        names, gene_index, m_up, m_down = score_sets(*_consensus(library))
        sig_up, sig_down, pool, covered = signature(gene_index)
        result = screen(m_up, m_down, sig_up, sig_down, pool)
        frame = pd.DataFrame(dict(library=library, perturbagen=names, **result))
        for tail in ("reverse", "aggravate"):
            frame[f"q_{tail}"] = multipletests(frame[f"p_{tail}"], method="fdr_bh")[1]
        frames.append(frame)
        report.append(
            f"{library}\n"
            f"  perturbagens {len(names)}; genes in library {len(gene_index)};"
            f" meta genes covered {covered}\n"
            f"  signature {sig_up.size} up / {sig_down.size} down (q < {MAX_Q}, MT- dropped);"
            f" null pool {pool.size}; permutations {N_PERM}\n"
            f"  reversing at q < 0.05: {int((frame.q_reverse < 0.05).sum())};"
            f" aggravating at q < 0.05: {int((frame.q_aggravate < 0.05).sum())}"
        )

    table = pd.concat(frames, ignore_index=True)
    table.to_csv(OUT_CSV, index=False)

    lines = [
        "Signature-reversal screen of the ALS CNS meta-analysis against LINCS L1000",
        "=" * 78,
        "score = (pert_down & disease_up) + (pert_up & disease_down) - the two agreeing overlaps.",
        "Positive means the perturbagen pushes the signature back towards control.",
        "Null: gene sets of the same sizes drawn from the meta-analysis genes the library covers.",
        "Blood-brain-barrier penetrance is NOT screened; check it by hand before taking anything forward.",
        "",
        *report,
    ]
    for library in LIBRARIES:
        sub = table[table.library == library]
        for tail, label in (("reverse", "reversing"), ("aggravate", "aggravating")):
            # Rank by score, not by p: with B permutations many perturbagens tie at the
            # p floor of 1/(B+1), and ordering those by p is arbitrary.
            passing = sub[sub[f"q_{tail}"] < 0.05]
            ranked = passing if not passing.empty else sub
            best = ranked.sort_values("score", ascending=tail == "aggravate").head(TOP_N)
            note = "" if not passing.empty else "  (none reached q < 0.05; showing the strongest scores)"
            lines += ["", f"Top {TOP_N} {label} ({library.split('_')[-3]}), ranked by score:{note}",
                      "  perturbagen                       score         p            q"]
            for _, row in best.iterrows():
                mark = "  <- stable core gene" if row.perturbagen.split("-")[0] in core else ""
                lines.append(
                    f"  {row.perturbagen[:32]:<32} {row.score:6d} {row[f'p_{tail}']:9.4f}"
                    f" {row[f'q_{tail}']:12.3g}{mark}"
                )
    OUT_TXT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
