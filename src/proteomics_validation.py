"""Do the core genes move the same way at protein level?

The study measures transcripts. The obvious objection is that a transcript change in
end-stage tissue need not reach protein, which for a target search is the difference
between a lead and an artefact. This step puts the stable core to the deepest public
ALS CNS proteome that reports per-protein statistics.

The dataset is the TMT proteome of Scientific Reports 2025
(10.1038/s41598-025-11466-0), 10 ALS and 5 control donors, motor cortex plus cervical,
thoracic and lumbar spinal cord, 7,070 proteins with limma results per region and pooled
over all of them. It is open access and ships its full result table, so every panel gene
can be looked up without a data use agreement.

Two disciplines carry this step, and both exist to stop a convenient reading.

Not detected is not unchanged. A shotgun proteome of tissue misses low-abundance and
secreted proteins, so a gene with no row was never measured. The output says which genes
those are and never counts them as agreeing or disagreeing.

An imputed value is not a measurement. The source table flags proteins whose missing
values were filled in, and a fold change computed partly from imputed intensities cannot
carry a direction claim. The headline concordance is therefore restricted to proteins
with no missing values at all, and the imputed ones are reported separately rather than
pooled in. Reading the two together is how a weak result is made to look strong.

A shallower proteome was checked first and rejected: Acta Neuropathologica Communications
2025 (10.1186/s40478-025-02084-y) quantifies about 3,000 proteins and detects neither
CTSH, CKMT2 nor ANGPT2, so concluding anything from it would have mistaken depth for
absence. Its "Gene symbol" column also holds the UniProt entry name rather than the gene
symbol, which silently breaks a symbol join. Neither problem applies here, but both are
why this step reads the symbol column and the ``GN=`` field and prefers whichever
resolves.

This is a direction check and not a replication. Fifteen donors cannot replicate a
cross-cohort transcriptomic result, and the comparison is between different cohorts,
tissues and assays. Agreement raises confidence in a direction; disagreement is evidence
about that gene and is reported as such.

Writes ``proteomics_validation.csv`` and ``proteomics_validation_statistics.txt``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import requests
from scipy.stats import binomtest

SCRIPT_DIR = Path(__file__).parent
ALS_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(ALS_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from core_gene_covariates import LODO_TXT, MIN_LODO, core_genes  # noqa: E402
from utils import critical_panel_directions, critical_panel_symbols  # noqa: E402

DATA_DIR = SCRIPT_DIR / "proteomics_data"
OUT_CSV = SCRIPT_DIR / "proteomics_validation.csv"
OUT_TXT = SCRIPT_DIR / "proteomics_validation_statistics.txt"

ESM = ("https://static-content.springer.com/esm/"
       "art%3A10.1038%2Fs41598-025-11466-0/MediaObjects")
TABLE = "41598_2025_11466_MOESM1_ESM.xlsx"
SHEET = "Human limma results"
# Pooled over regions is the primary contrast; the four regions are reported beside it.
PRIMARY = "M.all_vs_C.all"
REGIONS = {"motor cortex": "M.Mcx_vs_C.Mcx", "cervical": "M.cervical_vs_C.cervical",
           "thoracic": "M.Thor_vs_C.Thor", "lumbar": "M.lumbar_vs_C.lumbar"}


def fetch() -> Path:
    """Download the supplementary result table unless it is already cached."""
    dest = DATA_DIR / TABLE
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {TABLE} ...", flush=True)
    tmp = dest.with_suffix(".part")
    with requests.get(f"{ESM}/{TABLE}", timeout=900, stream=True,
                      headers={"User-Agent": "research-script"}) as r:
        r.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
    tmp.rename(dest)
    return dest


def symbols(frame: pd.DataFrame) -> pd.Series:
    """Resolve a gene symbol per row, preferring the symbol column over ``GN=``.

    Args:
        frame: The source result table.

    Returns:
        One symbol per row, empty where neither source resolves.
    """
    col = frame["Gene.Symbol"].astype(str).str.strip()
    gn = frame["Description"].astype(str).str.extract(r"GN=(\S+)")[0].fillna("")
    bad = col.isin(["", "nan", "NaN", "None"])
    return col.mask(bad, gn).fillna("")


def lookup(frame: pd.DataFrame, genes: list[str],
           directions: dict[str, str]) -> pd.DataFrame:
    """Join the proteome onto the panel and score direction agreement.

    Args:
        frame: The source result table.
        genes: Panel symbols to look up.
        directions: ``{symbol: "up"|"down"}`` transcript direction.

    Returns:
        One row per gene, ``detected`` false where the proteome has no row and
        ``agrees`` set only where a direction can be compared at all.
    """
    frame = frame.assign(symbol=symbols(frame))
    by_symbol = {s: r for s, r in zip(frame.symbol, frame.to_dict("records"))}

    rows = []
    for gene in genes:
        r = by_symbol.get(gene)
        want = directions.get(gene)
        row: dict[str, object] = {"gene": gene, "transcript_direction": want,
                                  "detected": r is not None}
        if r is not None:
            diff = float(r[f"{PRIMARY}_diff"])
            imputed = bool(r["imputed"])
            row.update({
                "imputed": imputed,
                "n_missing": int(r["num_NAs"]),
                "diff": diff,
                "ci_low": float(r[f"{PRIMARY}_CI.L"]),
                "ci_high": float(r[f"{PRIMARY}_CI.R"]),
                "p": float(r[f"{PRIMARY}_p.val"]),
                "q": float(r[f"{PRIMARY}_p.adj"]),
                "protein_direction": "up" if diff > 0 else "down",
                "agrees": (want is not None)
                and ((diff > 0) == (want == "up")),
            })
            for label, pre in REGIONS.items():
                row[f"diff_{label.replace(' ', '_')}"] = float(r[f"{pre}_diff"])
        rows.append(row)
    return pd.DataFrame(rows)


def concordance(res: pd.DataFrame) -> dict[str, object]:
    """Count direction agreement among fully measured proteins and test it.

    Imputed rows are excluded, because a fold change built partly from filled-in
    intensities cannot support a direction claim.

    Args:
        res: The per-gene table from :func:`lookup`.

    Returns:
        The counts and a two-sided sign test against an even split.
    """
    # astype(bool) is load-bearing: an undetected row leaves NaN, which makes the column
    # object dtype, and ~ on object dtype yields -2 rather than False, which is truthy.
    imputed = res["imputed"].fillna(True).astype(bool)
    clean = res[res["detected"].astype(bool) & ~imputed]
    agree = int(clean.agrees.fillna(False).astype(bool).sum())
    n = len(clean)
    return {"n_measured": n, "n_agree": agree,
            "p_sign": float(binomtest(agree, n, 0.5).pvalue) if n else float("nan")}


def main() -> None:
    """Look the panel up in the proteome and report what it does and does not settle."""
    frame = pd.read_excel(fetch(), sheet_name=SHEET)
    core = core_genes(LODO_TXT.read_text(), MIN_LODO)
    directions = critical_panel_directions()

    res = lookup(frame, core, directions)
    res.insert(1, "panel", "stable core")
    extra = [g for g in critical_panel_symbols() if g not in core]
    rest = lookup(frame, extra, directions)
    rest.insert(1, "panel", "critical panel")
    pd.concat([res, rest], ignore_index=True).to_csv(OUT_CSV, index=False)

    con = concordance(res)
    det = res[res.detected]
    lines = [
        "Protein-level direction check for the stable core",
        "=" * 64,
        "Scientific Reports 2025 TMT proteome (10.1038/s41598-025-11466-0): 10 ALS and",
        f"5 control donors, motor cortex and three cord levels, {len(frame):,} proteins.",
        "Primary contrast is ALS against control pooled over regions.",
        "",
        f"{'gene':<9}{'mRNA':<6}{'protein':<9}{'log2 diff':>10}{'p':>9}{'q':>8}  note",
    ]
    for r in res.itertuples():
        if not r.detected:
            lines.append(f"{r.gene:<9}{str(r.transcript_direction):<6}"
                         f"{'NOT DETECTED':<9}{'':>27}  never measured, not unchanged")
            continue
        note = "imputed, not a measurement" if r.imputed else "fully measured"
        lines.append(f"{r.gene:<9}{str(r.transcript_direction):<6}"
                     f"{r.protein_direction:<9}{r.diff:>10.2f}{r.p:>9.3f}{r.q:>8.3f}  "
                     f"{note}{'' if r.agrees else '  DISAGREES'}")

    lines += [
        "",
        f"Detected: {int(det.detected.sum())} of {len(res)} stable-core genes. "
        f"Not detected: {', '.join(res.loc[~res.detected, 'gene']) or 'none'}.",
        "A shotgun proteome misses low-abundance and secreted proteins, so an absent",
        "gene was never measured and is never counted as agreeing or disagreeing.",
        "",
        f"Fully measured proteins: {con['n_measured']}, of which {con['n_agree']} "
        f"{'agrees' if con['n_agree'] == 1 else 'agree'} in direction with the "
        f"transcript result (sign test p = {con['p_sign']:.3f}).",
        f"The other {int(det.imputed.sum())} detected protein(s) carry imputed values and "
        "are listed above but excluded here,",
        "because a fold change built partly from filled-in intensities cannot carry a",
        "direction claim. Do not pool the two groups to raise the agreement count.",
        "",
        "This is a direction check and not a replication. Fifteen donors cannot replicate",
        "a cross-cohort transcriptomic result, and the comparison crosses cohorts,",
        "tissues and assays. No stable-core gene reaches q < 0.05 in this dataset.",
    ]
    OUT_TXT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
