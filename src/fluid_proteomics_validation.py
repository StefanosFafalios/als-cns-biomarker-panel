"""Are the stable-core genes measurable and disturbed in CSF and plasma?

Step 46 tried to confirm the transcript directions in post-mortem CNS tissue proteomes
and could not: CTSH, CKMT2 and AKR1C2 were detected only with imputed values, and ANGPT2
was never measured at all. That failure has a technical cause rather than a biological
one. Angiopoietin-2 is secreted and cathepsin H is a lysosomal protease, and a shotgun
proteome of ground tissue is the wrong instrument for both. Affinity platforms applied to
biofluid are the right one, so this step asks the same question where these proteins can
actually be seen.

The data is the Target ALS Global Natural History Study (medRxiv 2026.06.13.26355379),
which assayed CSF and plasma from sporadic ALS donors and healthy controls on two
platforms, TMTpro mass spectrometry and Olink HT, and publishes per-protein statistics
for all four combinations. It is a preprint, which the manuscript states wherever this
result is quoted.

**The success criterion is fixed here, before the numbers were looked at**, because for a
secreted protein the tissue direction makes no clean prediction about the fluid
direction: lower production and increased shedding from a damaged barrier move tissue and
fluid in opposite ways, and both are consistent with the vascular finding this study
reports. Writing the criterion after seeing the result would therefore let either
direction be claimed as support.

- **Primary, pre-specified.** A gene counts as supported when it is altered in ALS fluid
  at FDR < 0.05 on at least one platform, *in either direction*. The claim being tested is
  that these genes are measurable and disturbed in a clinically accessible compartment,
  not that fluid reproduces the tissue sign.
- **Secondary, descriptive only.** Agreement between the fluid direction and the tissue
  transcript direction is reported per gene and never used as the criterion.
- **Untestable is not null.** A gene absent from a platform was not measured there, and is
  never counted as unchanged. This is the same rule as steps 43, 44 and 46.
- **No cherry-picking across the four tests.** Every gene is reported in all four
  fluid-by-platform combinations that cover it, and the count of significant lookups is
  set against the number expected by chance at the same threshold.

CSF is the primary compartment because it is CNS-proximal; plasma is reported beside it
and is the weaker evidence of the two.

Writes ``fluid_proteomics_validation.csv`` and
``fluid_proteomics_validation_statistics.txt``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import requests

SCRIPT_DIR = Path(__file__).parent
ALS_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(ALS_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from core_gene_covariates import LODO_TXT, MIN_LODO, core_genes  # noqa: E402
from utils import critical_panel_directions  # noqa: E402

DATA_DIR = SCRIPT_DIR / "fluid_proteomics_data"
OUT_CSV = SCRIPT_DIR / "fluid_proteomics_validation.csv"
OUT_TXT = SCRIPT_DIR / "fluid_proteomics_validation_statistics.txt"

BASE = ("https://www.medrxiv.org/content/medrxiv/early/2026/06/23/"
        "2026.06.13.26355379")
# media-4 is CSF and media-5 plasma, established from the preprint's own reported counts
# of differentially abundant proteins (297 by mass spectrometry and 40 by Olink in CSF).
SOURCES = {"CSF": "media-4.xlsx", "plasma": "media-5.xlsx"}
SHEETS = {"TMT MS": "TMT MS HCvs.sALS", "Olink HT": "Olink HC vs sALS"}
FDR = 0.05


def fetch(name: str) -> Path:
    """Download one supplementary table unless it is already cached."""
    dest = DATA_DIR / name
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    n = name.split("-")[1].split(".")[0]
    print(f"  downloading {name} ...", flush=True)
    tmp = dest.with_suffix(".part")
    with requests.get(f"{BASE}/DC{n}/embed/{name}?download=true", timeout=900,
                      stream=True, headers={"User-Agent": "research-script"}) as r:
        r.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
    tmp.rename(dest)
    return dest


def lookup(frames: dict[tuple[str, str], pd.DataFrame], genes: list[str],
           directions: dict[str, str]) -> pd.DataFrame:
    """Look every gene up in every fluid-by-platform table that covers it.

    Args:
        frames: ``{(fluid, platform): table}``.
        genes: Gene symbols to look up.
        directions: ``{symbol: "up"|"down"}`` tissue transcript direction.

    Returns:
        One row per gene and assay, ``measured`` false where the platform has no row.
    """
    rows = []
    for gene in genes:
        want = directions.get(gene)
        for (fluid, platform), frame in frames.items():
            hit = frame[frame.symbol == gene]
            row: dict[str, object] = {"gene": gene, "fluid": fluid,
                                      "platform": platform,
                                      "tissue_direction": directions.get(gene),
                                      "measured": len(hit) > 0}
            if len(hit):
                r = hit.iloc[0]
                lfc = float(r.log2FC)
                row.update({
                    "log2FC": lfc,
                    "p": float(r.p),
                    "fdr": float(r.fdr),
                    "fluid_direction": "up" if lfc > 0 else "down",
                    "significant": bool(float(r.fdr) < FDR),
                    "agrees_with_tissue": want is not None
                    and (lfc > 0) == (want == "up"),
                })
            rows.append(row)
    return pd.DataFrame(rows)


def load() -> dict[tuple[str, str], pd.DataFrame]:
    """Read the four fluid-by-platform tables into a common shape."""
    frames: dict[tuple[str, str], pd.DataFrame] = {}
    for fluid, name in SOURCES.items():
        path = fetch(name)
        for platform, sheet in SHEETS.items():
            d = pd.read_excel(path, sheet_name=sheet)
            cols = {c.lower().strip(): c for c in d.columns}
            # The column named "Entrez Gene ID" in fact holds gene symbols.
            d = d.rename(columns={cols["entrez gene id"]: "symbol",
                                  cols["p value"]: "p", cols["adj fdr"]: "fdr",
                                  cols["log2fc"]: "log2FC"})
            d["symbol"] = d.symbol.astype(str).str.strip()
            for c in ("p", "fdr", "log2FC"):
                d[c] = pd.to_numeric(d[c], errors="coerce")
            frames[(fluid, platform)] = d.dropna(subset=["log2FC", "fdr"])
    return frames


def main() -> None:
    """Report where the stable core is measurable in fluid and where it is disturbed."""
    frames = load()
    core = core_genes(LODO_TXT.read_text(), MIN_LODO)
    directions = critical_panel_directions()
    res = lookup(frames, core, directions)
    res.to_csv(OUT_CSV, index=False)

    meas = res[res.measured]
    sig = meas[meas.significant.fillna(False).astype(bool)]
    expected = len(meas) * FDR

    lines = [
        "Stable core in ALS CSF and plasma",
        "=" * 70,
        "Target ALS Global Natural History Study (medRxiv 2026.06.13.26355379, preprint).",
        "Sporadic ALS against healthy controls, two platforms per fluid.",
        "Pre-specified criterion: altered at FDR < 0.05 on at least one platform, in",
        "either direction. Tissue-direction agreement is descriptive only.",
        "",
        f"{'gene':<9}{'fluid':<8}{'platform':<10}{'log2FC':>9}{'FDR':>10}  note",
    ]
    for r in res.sort_values(["gene", "fluid", "platform"]).itertuples():
        if not r.measured:
            lines.append(f"{r.gene:<9}{r.fluid:<8}{r.platform:<10}"
                         f"{'not on platform':>19}  never measured, not unchanged")
            continue
        flag = "SIGNIFICANT" if r.significant else ""
        tis = "agrees" if r.agrees_with_tissue else "opposite"
        lines.append(f"{r.gene:<9}{r.fluid:<8}{r.platform:<10}{r.log2FC:>9.2f}"
                     f"{r.fdr:>10.3g}  {flag} ({tis} tissue)".rstrip())

    hits = sorted(set(sig.gene))
    lines += [
        "",
        f"Measured in {len(set(meas.gene))} of {len(core)} stable-core genes across "
        f"{len(meas)} gene-by-assay lookups.",
        f"Significant at FDR < {FDR}: {len(sig)} lookups against {expected:.1f} expected "
        f"by chance.",
        f"Genes meeting the pre-specified criterion: {', '.join(hits) or 'none'}.",
        "",
        "Not measured anywhere: "
        f"{', '.join(sorted(set(core) - set(meas.gene))) or 'none'}.",
        "A gene absent from a platform was not assayed there and is never counted as",
        "unchanged.",
        "",
        "Direction between fluid and tissue is reported but is not evidence either way:",
        "for a secreted protein, lower production and increased shedding from a damaged",
        "barrier move tissue and fluid in opposite directions, and this study cannot tell",
        "them apart.",
    ]
    OUT_TXT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
