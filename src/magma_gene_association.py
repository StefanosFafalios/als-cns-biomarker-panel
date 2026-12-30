"""Do the panel genes carry a common-variant burden in ALS GWAS?

Companion to step 43. That step asked the rare-variant question with Project MinE
exomes; this one asks the common-variant question with MAGMA on the van Rheenen et al.
2021 GWAS, and the two together are the study's whole genetic arm.

Why MAGMA and not colocalization or Mendelian randomisation. Both of those need a
cis-eQTL in spinal cord, where the largest panel is far too small to give most genes a
usable instrument, so a null there cannot be told from no power (``research_plan.md``
records the sizes). MAGMA needs no eQTL at all: it aggregates SNP p-values within a gene
against an LD reference and returns a calibrated gene-level p-value, so the sample size
that matters is the GWAS's, not the eQTL panel's.

Two questions are asked, and the second is the one step 43 could not ask:

1. Per gene, a gene-based p-value, ranked genome-wide, directly parallel to step 43's
   per-gene lookup.
2. Per panel, MAGMA's *competitive* gene-set test, which asks whether the panel's genes
   are more strongly associated than the rest of the genome. A panel is a set, and only a
   set-level test can say whether the set as a whole is enriched.

As in step 43 the expected answer is null, and that is again the point. Discovery
excluded genes with an Open Targets overall score at or above 0.1 through
``known_als_exclusion.csv``, and that score aggregates genetic association, so the genes
a GWAS is powered to find were removed before discovery began. Read a null as the
exclusion having worked. This is a weaker check than step 43's, because here the
exclusion acts on nearly the same evidence the test uses, which makes the two partly
circular. Say so when reporting it. A null is never evidence against a gene: a gene can
change in diseased tissue without carrying common risk variants, which is what a
downstream or reactive change looks like.

Inputs, all open and without a data use agreement:

- ``GCST90027164``, the **European-ancestry** meta-analysis (138,086 samples). The
  research plan named ``GCST90027163``, but that is the cross-ancestry meta-analysis,
  whose LD does not match any single reference panel. MAGMA needs the ancestry of the
  GWAS and of the reference panel to agree, so the European-only release is the correct
  input and ``...163`` would have been a mismatch.
- 1000 Genomes phase 3 European reference, as published for MAGMA.
- MAGMA v1.10 and its build 37 gene locations. The binary may not be redistributed under
  its licence, so it is downloaded here and never committed.

Gene locations cover protein-coding genes only, so the panel's non-coding entries have
no row and are untestable rather than null, exactly as in step 43. Counting an untestable
gene as a null would claim a test that was never run.

Each external command is skipped when its output is already present, so a rerun resumes
rather than repeating an hour of gene analysis. Delete ``magma_data/`` to start over.

Writes ``magma_gene_association.csv``, ``magma_gene_sets.csv`` and
``magma_gene_association_statistics.txt``.
"""

from __future__ import annotations

import gzip
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd
import requests
from statsmodels.stats.multitest import multipletests

SCRIPT_DIR = Path(__file__).parent
ALS_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(ALS_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from core_gene_covariates import LODO_TXT, MIN_LODO, core_genes  # noqa: E402
from utils import core_panel_symbols, critical_panel_symbols, gene_info  # noqa: E402

DATA_DIR = SCRIPT_DIR / "magma_data"
OUT_CSV = SCRIPT_DIR / "magma_gene_association.csv"
OUT_SETS = SCRIPT_DIR / "magma_gene_sets.csv"
OUT_TXT = SCRIPT_DIR / "magma_gene_association_statistics.txt"

MAGMA_ZIP = "https://raw.githubusercontent.com/cadeleeuw/MAGMA/main/program/magma_v1.10_static.zip"
GENE_LOC_URL = "https://raw.githubusercontent.com/cadeleeuw/MAGMA/main/auxiliary/NCBI37.3.gene.loc"
REF_URL = "https://zenodo.org/records/24716621/files/g1000_eur.zip?download=1"
# European-ancestry meta-analysis of van Rheenen et al. 2021; see the module docstring on
# why this is not GCST90027163. Served over http because EBI's https frontend refuses
# connections; the published md5 below is checked after download.
GWAS_URL = ("http://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/"
            "GCST90027001-GCST90028000/GCST90027164/GCST90027164_buildGRCh37.tsv.gz")
GWAS_MD5 = "705fa6657d75163d313138798ce9a579"

# Gene-body only is the primary definition; 35 kb upstream / 10 kb downstream is the
# common convention and is run as a sensitivity, because the window is the first thing a
# referee asks about and a wide one can lend a gene its neighbour's signal.
WINDOWS = {"w0": None, "w35_10": "35,10"}
GENOME_WIDE = 2.5e-6  # MAGMA's conventional gene-based threshold, ~0.05/20,000
MEM_CAP = "6G"
# Established ALS genes used only as a positive control; all are excluded from the panel
# upstream, so they never appear in a result here.
ALS_CONTROLS = ("C9orf72", "SCFD1", "UNC13A", "TBK1", "GPX3", "TNIP1", "NEK1", "KIF5A",
                "SOD1", "SARM1", "C21orf2", "TARDBP", "ATXN2", "MOBP")


def fetch(url: str, name: str, md5: str | None = None) -> Path:
    """Download one file into DATA_DIR unless it is already there, checking its md5."""
    dest = DATA_DIR / name
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {name} ...", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, timeout=1800, stream=True,
                      headers={"User-Agent": "research-script"}) as r:
        r.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
    if md5:
        import hashlib

        got = hashlib.md5(tmp.read_bytes()).hexdigest()  # noqa: S324 - integrity, not security
        if got != md5:
            tmp.unlink()
            raise RuntimeError(f"{name}: md5 {got} != published {md5}")
    tmp.rename(dest)
    return dest


def prepare() -> tuple[Path, Path, Path, Path]:
    """Download and unpack everything MAGMA needs.

    Returns:
        Paths to the magma binary, the reference bfile prefix, the gene locations and
        the decompressed summary statistics.
    """
    gene_loc = fetch(GENE_LOC_URL, "NCBI37.3.gene.loc")

    binary = DATA_DIR / "bin" / "magma"
    if not binary.exists():
        zf = fetch(MAGMA_ZIP, "magma_v1.10_static.zip")
        with zipfile.ZipFile(zf) as z:
            z.extractall(DATA_DIR / "bin")
    binary.chmod(0o755)

    bfile = DATA_DIR / "ref" / "g1000_eur"
    if not bfile.with_suffix(".bim").exists():
        zf = fetch(REF_URL, "g1000_eur.zip")
        with zipfile.ZipFile(zf) as z:
            z.extractall(DATA_DIR / "ref")

    # MAGMA reads a plain table far more predictably than a gzipped one, and the
    # decompressed copy is reused by both window runs.
    sumstats = DATA_DIR / "GCST90027164.tsv"
    if not sumstats.exists():
        gz = fetch(GWAS_URL, "GCST90027164_buildGRCh37.tsv.gz", md5=GWAS_MD5)
        print("  decompressing summary statistics ...", flush=True)
        tmp = sumstats.with_suffix(".part")
        with gzip.open(gz, "rb") as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 22)
        tmp.rename(sumstats)
    return binary, bfile, gene_loc, sumstats


def run_magma(binary: Path, args: list[str], sentinel: Path, label: str) -> None:
    """Run one capped MAGMA command unless its output already exists."""
    if sentinel.exists():
        print(f"  {label}: already done", flush=True)
        return
    print(f"  {label}: running ...", flush=True)
    cmd = ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={MEM_CAP}",
           str(binary), *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if not sentinel.exists():
        raise RuntimeError(f"{label} failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}")


def write_set_file(gene_loc: Path, panels: dict[str, list[str]]) -> tuple[Path, dict]:
    """Write MAGMA's set-annotation file and report how each panel gene mapped.

    MAGMA identifies genes by the Entrez IDs of its gene-location file, so a panel
    symbol is testable only if it has a row there. Symbols are matched first, then the
    project's cached Entrez IDs, which catches genes renamed since the 2018 locations.

    Args:
        gene_loc: MAGMA's build 37 gene-location file.
        panels: ``{panel name: symbols}``.

    Returns:
        The set file's path, and ``{symbol: entrez or None}`` for every panel gene.
    """
    loc = pd.read_csv(gene_loc, sep="\t", header=None,
                      names=["entrez", "chr", "start", "stop", "strand", "symbol"])
    by_symbol = dict(zip(loc.symbol, loc.entrez))
    known = set(loc.entrez)

    every = sorted({g for syms in panels.values() for g in syms})
    cached = gene_info(every)
    mapped: dict[str, int | None] = {}
    for g in every:
        entrez = by_symbol.get(g)
        if entrez is None:
            alt = cached.get(g, {}).get("entrez")
            entrez = int(alt) if alt and int(alt) in known else None
        mapped[g] = int(entrez) if entrez is not None else None

    dest = DATA_DIR / "panels.setannot"
    lines = []
    for name, syms in panels.items():
        ids = [str(mapped[g]) for g in syms if mapped[g] is not None]
        lines.append(" ".join([name, *ids]))
    dest.write_text("\n".join(lines) + "\n")
    return dest, mapped


def collect_genes(genes_out: Path, mapped: dict[str, int | None],
                  panels: dict[str, list[str]]) -> pd.DataFrame:
    """Join MAGMA's gene results onto the panel, ranking each gene genome-wide.

    Args:
        genes_out: MAGMA's ``.genes.out``.
        mapped: ``{symbol: entrez or None}`` from :func:`write_set_file`.
        panels: ``{panel name: symbols}``, used only to label membership.

    Returns:
        One row per panel gene, with ``tested`` false where MAGMA had no row.
    """
    res = pd.read_csv(genes_out, sep=r"\s+")
    res["rank"] = res.P.rank(method="min")
    by_id = res.set_index("GENE")

    rows = []
    for gene, entrez in sorted(mapped.items()):
        row = by_id.loc[entrez] if entrez in by_id.index else None
        member = [n for n, syms in panels.items() if gene in syms]
        rows.append({
            "gene": gene,
            "panel": "+".join(member),
            "entrez": entrez,
            "tested": row is not None,
            "chr": None if row is None else int(row.CHR),
            "n_snps": None if row is None else int(row.NSNPS),
            "z": None if row is None else float(row.ZSTAT),
            "p": None if row is None else float(row.P),
            "rank": None if row is None else int(row["rank"]),
            "n_genes": len(res),
        })
    out = pd.DataFrame(rows)
    out["q"] = pd.NA
    ok = out.tested & out.p.notna()
    if ok.any():
        out.loc[ok, "q"] = multipletests(out.loc[ok, "p"], method="fdr_bh")[1]
    return out.sort_values(["tested", "p"], ascending=[False, True], ignore_index=True)


def locus_context(genes_out: Path, gene_loc: Path, symbols: list[str],
                  flank: int = 500_000) -> dict[str, tuple[str, float, int]]:
    """Find the most associated gene near each of ``symbols``.

    A gene-based test assigns a locus's signal to every gene in it, so a panel gene can
    look associated because a neighbour drives the locus. Reporting the best gene nearby
    keeps the write-up from claiming a resolution MAGMA does not have.

    Args:
        genes_out: MAGMA's ``.genes.out``.
        gene_loc: MAGMA's gene-location file.
        symbols: Gene symbols to look up.
        flank: Distance each side of the gene body, in bases.

    Returns:
        ``{symbol: (best neighbour, its p, its distance in bases)}``, the gene itself
        excluded; absent where the gene has no row.
    """
    loc = pd.read_csv(gene_loc, sep="\t", header=None,
                      names=["entrez", "chr", "start", "stop", "strand", "symbol"])
    res = pd.read_csv(genes_out, sep=r"\s+").merge(loc, left_on="GENE", right_on="entrez")

    out = {}
    for sym in symbols:
        hit = res[res.symbol == sym]
        if hit.empty:
            continue
        g = hit.iloc[0]
        near = res[(res.chr == g.chr) & (res.stop > g.start - flank)
                   & (res.start < g.stop + flank) & (res.symbol != sym)]
        if near.empty:
            continue
        best = near.loc[near.P.idxmin()]
        gap = max(0, int(best.start) - int(g.stop), int(g.start) - int(best.stop))
        out[sym] = (str(best.symbol), float(best.P), gap)
    return out


def control_ranks(genes_out: Path, gene_loc: Path) -> list[tuple[str, int]]:
    """Rank established ALS genes, as a check that the run worked at all.

    These are reference genes, not panel genes, and the panel excludes them. If the
    pipeline is sound the loci van Rheenen et al. report should sit at the top, so a
    panel null means the panel is null and not that the analysis silently failed.

    Args:
        genes_out: MAGMA's ``.genes.out``.
        gene_loc: MAGMA's gene-location file.

    Returns:
        ``[(symbol, genome-wide rank)]`` for the controls present, best first.
    """
    loc = pd.read_csv(gene_loc, sep="\t", header=None,
                      names=["entrez", "chr", "start", "stop", "strand", "symbol"])
    res = pd.read_csv(genes_out, sep=r"\s+").merge(loc, left_on="GENE", right_on="entrez")
    res["rank"] = res.P.rank(method="min")
    sub = res[res.symbol.isin(ALS_CONTROLS)].sort_values("P")
    return [(str(r.symbol), int(r.rank)) for r in sub.itertuples()]


def main() -> None:
    """Run MAGMA for both windows and report the panel's common-variant association."""
    binary, bfile, gene_loc, sumstats = prepare()

    panels = {"core50": core_panel_symbols(),
              "critical21": critical_panel_symbols(),
              "stable_core": core_genes(LODO_TXT.read_text(), MIN_LODO)}
    set_file, mapped = write_set_file(gene_loc, panels)

    genes, sets = {}, {}
    for tag, window in WINDOWS.items():
        annot = DATA_DIR / f"annot_{tag}"
        run_magma(binary,
                  ["--annotate", *([f"window={window}"] if window else []),
                   "--snp-loc", str(bfile.with_suffix(".bim")),
                   "--gene-loc", str(gene_loc), "--out", str(annot)],
                  annot.with_suffix(".genes.annot"), f"annotate {tag}")

        gene_out = DATA_DIR / f"genes_{tag}"
        run_magma(binary,
                  ["--bfile", str(bfile),
                   "--pval", str(sumstats), "use=rsid,p_value", "ncol=N_effective",
                   "--gene-annot", str(annot.with_suffix(".genes.annot")),
                   "--out", str(gene_out)],
                  gene_out.with_suffix(".genes.out"), f"gene analysis {tag}")

        set_out = DATA_DIR / f"sets_{tag}"
        run_magma(binary,
                  ["--gene-results", str(gene_out.with_suffix(".genes.raw")),
                   "--set-annot", str(set_file), "--out", str(set_out)],
                  set_out.with_suffix(".gsa.out"), f"gene-set analysis {tag}")

        genes[tag] = collect_genes(gene_out.with_suffix(".genes.out"), mapped, panels)
        gsa = pd.read_csv(set_out.with_suffix(".gsa.out"), sep=r"\s+", comment="#")
        sets[tag] = gsa.assign(window=window or "gene body only")

    res = genes["w0"]
    res.to_csv(OUT_CSV, index=False)
    allsets = pd.concat(sets.values(), ignore_index=True)
    allsets.to_csv(OUT_SETS, index=False)

    tested = res[res.tested]
    hits = tested[tested.p < GENOME_WIDE]
    sens = genes["w35_10"].set_index("gene").p
    n_genes = int(res.n_genes.iloc[0])
    control = control_ranks(DATA_DIR / "genes_w0.genes.out", gene_loc)
    lines = [
        "MAGMA gene-based association of the panel genes",
        "van Rheenen et al. 2021, European-ancestry meta-analysis (GCST90027164,",
        f"138,086 samples); 1000 Genomes phase 3 EUR reference; {n_genes:,} genes tested.",
        "",
        "Positive control, established ALS genes by genome-wide rank here:",
        "  " + ", ".join(f"{s} {rk:,}" for s, rk in control),
        "",
        "Primary window is the gene body; the 35,10 kb window is a sensitivity.",
        "",
        f"{'gene':<10}{'panel':<24}{'p':>10}{'q':>9}{'rank':>8}{'p(35,10)':>11}",
    ]
    for r in res.itertuples():
        if not r.tested:
            lines.append(f"{r.gene:<10}{r.panel:<24}  NOT TESTABLE "
                         "(no protein-coding gene location)")
            continue
        alt = sens.get(r.gene)
        lines.append(f"{r.gene:<10}{r.panel:<24}{r.p:>10.3g}{float(r.q):>9.2g}"
                     f"{r.rank:>8.0f}{(alt if alt is not None else float('nan')):>11.3g}")

    nominal = tested[tested.p < 0.05].sort_values("p")
    context = locus_context(DATA_DIR / "genes_w0.genes.out", gene_loc, list(nominal.gene))
    lines += [
        "",
        f"{len(hits)} panel gene(s) reach the genome-wide gene-based threshold "
        f"(p < {GENOME_WIDE:g}) under the primary gene-body window.",
    ]
    crossed = sorted(g for g, p in sens.items() if pd.notna(p) and p < GENOME_WIDE)
    if crossed:
        lines.append("Under the 35,10 kb sensitivity window this changes for "
                     + ", ".join(f"{g} (p = {sens[g]:.3g})" for g in crossed)
                     + ", so the threshold crossing depends on the window and is "
                       "reported as such, never as a hit.")
    for name, syms in panels.items():
        sub = res[res.gene.isin(syms)]
        lines.append(f"  {name}: {int(sub.tested.sum())} of {len(sub)} testable, "
                     f"{int((~sub.tested).sum())} with no protein-coding gene location")
    lines += [
        "",
        "Nominally significant (p < 0.05), hypothesis-generating and not findings.",
        "'nearest stronger' names the most associated gene within 500 kb: a gene-based",
        "test shares a locus's signal across every gene in it and cannot say which gene",
        "carries it, so a panel gene with a stronger neighbour is a locus, not a result:",
    ]
    for r in nominal.itertuples():
        line = (f"  {r.gene}: p = {r.p:.3g}, q = {float(r.q):.2g}, rank "
                f"{int(r.rank):,} of {n_genes:,}")
        near = context.get(r.gene)
        if near and near[1] < r.p:
            line += (f"; nearest stronger {near[0]} p = {near[1]:.3g} "
                     f"at {near[2] / 1000:.0f} kb")
        lines.append(line)
    lines += [
        "",
        "Competitive gene-set tests (is the panel more associated than the rest of the",
        "genome?):",
    ]
    for r in allsets.itertuples():
        lines.append(f"  {r.VARIABLE:<14}{r.window:<18}{int(r.NGENES):>4} genes  "
                     f"beta = {r.BETA:>7.3f}  p = {r.P:.3g}")
    lines += [
        "",
        "The set test is not robust to the window: read the two windows together and",
        "report both, because a set that is nominal under one definition and not the",
        "other is a trend, not an enrichment.",
        "",
        "A null is the expected result and checks the design: the known-ALS-gene",
        "exclusion drops genes with an Open Targets overall score at or above 0.1, and",
        "that score aggregates genetic association, so the genes this test is powered to",
        "find were removed before discovery. That also makes this check partly circular,",
        "more so than step 43's rare-variant lookup, because the exclusion and the test",
        "rest on nearly the same evidence. A null is not evidence against a gene: a gene",
        "can change in diseased tissue without carrying common risk variants.",
    ]
    OUT_TXT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
