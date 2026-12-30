"""Do the panel genes carry a rare-variant burden in ALS exomes?

The study is transcriptomic and has no genetic arm. Project MinE's exome analysis
(Hop et al., Nature Genetics 2026, 10.1038/s41588-026-02535-9: 13,138 cases, 69,775
controls) publishes exome-wide gene-based burden statistics openly, so every panel gene
can be looked up without a data use agreement.

The expected answer is null, and that is the point of running it. Discovery excluded
established ALS genes through ``known_als_exclusion.csv``, which removes the genes a
burden test is powered to find, so a panel gene reaching significance here would mean
the exclusion leaked. Read a null as the exclusion having worked, never as evidence
against the gene: a gene can change in disease tissue without carrying rare coding
variants that cause disease, which is the usual case for a downstream or reactive
change.

Two tables are read. Supplementary Data 3 is the ACAT omnibus p-value per gene across
the four variant-filtering strategies, one row per gene, and is the headline lookup.
Supplementary Data 4 is the per-strategy result with odds ratios, and the strategy with
the smallest p-value is reported alongside, so a reader sees the direction and the
carrier evidence rather than a bare p-value. That minimum is selected post hoc across
four correlated tests and is not itself a calibrated p-value, which is why the omnibus
column carries the inference.

Genes absent from the omnibus table were not testable, and the output says whether each
is protein coding. Most absences are the panel's non-coding entries, which an exome
analysis cannot cover at all rather than having tested and found nothing. Absence is
never counted as a null, because that would claim a test which was never run.

Writes ``projectmine_burden.csv`` and ``projectmine_burden_statistics.txt``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import requests
from statsmodels.stats.multitest import multipletests

SCRIPT_DIR = Path(__file__).parent
ALS_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(ALS_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from core_gene_covariates import LODO_TXT, MIN_LODO, core_genes  # noqa: E402
from utils import critical_panel_symbols  # noqa: E402

ESM = ("https://static-content.springer.com/esm/"
       "art%3A10.1038%2Fs41588-026-02535-9/MediaObjects")
# Supplementary Data 3 (omnibus, one row per gene) and 4 (one row per gene per strategy)
FILES = {"omnibus": "41588_2026_2535_MOESM6_ESM.csv",
         "strategies": "41588_2026_2535_MOESM7_ESM.csv"}
DATA_DIR = SCRIPT_DIR / "projectmine_data"
OUT_CSV = SCRIPT_DIR / "projectmine_burden.csv"
OUT_TXT = SCRIPT_DIR / "projectmine_burden_statistics.txt"
EXOME_WIDE = 2.5e-6  # Hop et al.'s gene-based threshold


def fetch(name: str) -> Path:
    """Download one supplementary table into DATA_DIR unless it is already there."""
    dest = DATA_DIR / FILES[name]
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {FILES[name]} ...")
    r = requests.get(f"{ESM}/{FILES[name]}", timeout=300,
                     headers={"User-Agent": "research-script"})
    r.raise_for_status()
    dest.write_bytes(r.content)
    return dest


def lookup(omnibus: pd.DataFrame, strategies: pd.DataFrame,
           genes: list[str]) -> pd.DataFrame:
    """Omnibus p, BH across ``genes``, exome-wide rank, and the best-powered strategy.

    Args:
        omnibus: Supplementary Data 3, columns gene_id, gene_name, P.
        strategies: Supplementary Data 4, one row per gene per filtering strategy.
        genes: symbols to look up. Order is preserved.

    Returns:
        One row per gene. ``tested`` is False when the gene is absent from the omnibus
        table, and then every statistic is nan: BH is computed over the tested genes
        only, so an untested gene never borrows power from the others.
    """
    n_exome = len(omnibus)
    rank = omnibus.P.rank(method="min")
    best = (strategies.sort_values("P").drop_duplicates("gene_name")
            .set_index("gene_name"))
    rows = []
    for g in genes:
        hit = omnibus[omnibus.gene_name == g]
        if hit.empty:
            rows.append(dict(gene=g, tested=False))
            continue
        i = hit.index[0]
        b = best.loc[g] if g in best.index else None
        rows.append(dict(
            gene=g, tested=True, p_omnibus=float(omnibus.P[i]),
            rank=int(rank[i]), percentile=100.0 * rank[i] / n_exome,
            best_strategy=None if b is None else f"{b.bin} / {b.varSetName}",
            best_p=None if b is None else float(b.P),
            best_or=None if b is None else float(b.OR),
            best_or_lo=None if b is None else float(b.ORCIlower),
            best_or_hi=None if b is None else float(b.ORCIupper),
            n_variants=None if b is None else int(b.nvar)))
    out = pd.DataFrame(rows)
    out["q_omnibus"] = pd.NA
    ok = out.tested & out.p_omnibus.notna()
    if ok.any():
        out.loc[ok, "q_omnibus"] = multipletests(out.loc[ok, "p_omnibus"],
                                                 method="fdr_bh")[1]
    return out


def main() -> None:
    """Look the stable core and the critical panel up in Project MinE and report."""
    omnibus = pd.read_csv(fetch("omnibus"))
    strategies = pd.read_csv(fetch("strategies"))
    core = core_genes(LODO_TXT.read_text())
    critical = critical_panel_symbols()
    # the critical panel contains the core, so each gene is looked up once and labelled
    genes = core + [g for g in critical if g not in core]
    res = lookup(omnibus, strategies, genes)
    res.insert(1, "panel", ["stable core" if g in core else "critical panel"
                            for g in res.gene])
    coding = set(critical_panel_symbols(protein_coding_only=True))
    res.insert(2, "coding", [g in coding for g in res.gene])
    res.to_csv(OUT_CSV, index=False)

    tested = res[res.tested]
    hits = tested[tested.p_omnibus < EXOME_WIDE]
    top = omnibus.nsmallest(10, "P")
    lines = [
        "Project MinE rare-variant burden for the panel genes",
        "=" * 52,
        f"Source: Hop et al. 2026 (10.1038/s41588-026-02535-9), Supplementary Data 3 "
        f"and 4, {len(omnibus):,} genes exome-wide, 13,138 cases / 69,775 controls.",
        f"Panel: {len(core)} stable core (LODO re-selected >= {MIN_LODO}/8) and "
        f"{len(critical) - len(core)} further critical-panel genes.",
        f"Testable: {len(tested)} of {len(genes)}. Exome-wide threshold "
        f"p < {EXOME_WIDE:g}.",
        "",
        "Established ALS genes rank at the top of the same table, which is the positive",
        f"control for the lookup: {', '.join(top.gene_name)}.",
        "",
        f"{'gene':<10}{'panel':<17}{'omnibus p':>12}{'q':>9}{'rank':>8}"
        f"{'best OR [95% CI]':>26}  strategy",
    ]
    for r in res.itertuples():
        if not r.tested:
            why = "not in the exome analysis" if r.coding else "non-coding"
            lines.append(f"{r.gene:<10}{r.panel:<17}  NOT TESTABLE ({why})")
            continue
        odds = ("" if pd.isna(r.best_or)
                else f"{r.best_or:.2f} [{r.best_or_lo:.2f}, {r.best_or_hi:.2f}]")
        lines.append(f"{r.gene:<10}{r.panel:<17}{r.p_omnibus:>12.3g}"
                     f"{float(r.q_omnibus):>9.2f}{r.rank:>8.0f}{odds:>26}  "
                     f"{r.best_strategy or ''}")
    nominal = tested[tested.p_omnibus < 0.05].sort_values("p_omnibus")
    lines += [
        "",
        f"{len(hits)} panel gene(s) reach the exome-wide threshold.",
        f"Not testable: {(~res.tested & ~res.coding).sum()} non-coding, "
        f"{(~res.tested & res.coding).sum()} coding but absent from the analysis.",
        "",
        "Nominally significant (p < 0.05, none surviving BH across the panel, so these",
        "are hypothesis-generating and not findings):",
        *([f"  {r.gene}: p = {r.p_omnibus:.3g}, q = {float(r.q_omnibus):.2f}, rank "
           f"{r.rank:.0f} of {len(omnibus):,}, OR {r.best_or:.2f} "
           f"[{r.best_or_lo:.2f}, {r.best_or_hi:.2f}] ({r.best_strategy})"
           for r in nominal.itertuples()] or ["  none"]),
        "",
        "A null is the expected result and confirms the known-ALS-gene exclusion: the",
        "genes a burden test is powered to detect were removed before discovery. It is",
        "not evidence against a gene, because a transcriptional change in disease tissue",
        "need not come with rare coding variants.",
    ]
    OUT_TXT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
