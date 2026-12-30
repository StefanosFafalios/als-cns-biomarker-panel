"""Which genes track disease duration, onset site or C9orf72 status? (Step A2 of research_plan.md)

Step A1 (`regional_vulnerability.py`) asked where in the CNS a gene's ALS change is largest,
which is a spatial proxy for severity. This asks the temporal question directly: among ALS
donors, does a gene's expression relate to how long the disease lasted, to where it started, or
to carrying a C9orf72 expansion.

`nygc_clinical_association.py` (step 38) already tests these, but only for panel genes and as an
explicitly post-hoc analysis. Testing genome-wide with one FDR per family decides whether a panel
gene's association stands out against every other measured gene, which is the only way to read a
rank-based lead as evidence rather than as a coincidence.

Design, ALS donors only, one row per donor:
  * expression is z-scored within tissue and averaged per donor (`_donor_means`, as step 38), so
    a donor profiled in several regions contributes once and region is not a confounder;
  * each family fits ``gene ~ predictor + age at death + sex`` over the donors with that
    predictor known, and a second fit adds the seven deconvolution scores, averaged the same way;
  * duration enters as log months, because it is right-skewed, and every donor is deceased, so it
    is fully observed and needs no survival model;
  * standard errors are heteroskedasticity-robust (the sandwich of `cluster_ols` with one donor
    per cluster) and the p-value uses the residual degrees of freedom of the fit.

Outputs ``clinical_progression_genes.csv`` and ``clinical_progression_genes_statistics.txt``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

SCRIPT_DIR = Path(__file__).parent
ALS_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(ALS_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from core_gene_covariates import core_genes  # noqa: E402
from nygc_clinical_association import ST1, _donor_means, _st1  # noqa: E402
from regional_vulnerability import DECONV_CSV, MIN_DETECT, cluster_ols, ensg_symbols  # noqa: E402
from utils import load_dataset  # noqa: E402

LODO_TXT = SCRIPT_DIR / "lodo_trim_statistics.txt"
OUT_CSV = SCRIPT_DIR / "clinical_progression_genes.csv"
OUT_TXT = SCRIPT_DIR / "clinical_progression_genes_statistics.txt"

FAMILIES = {
    "duration": "log disease duration in months (positive: higher expression, longer disease)",
    "bulbar": "bulbar vs limb onset (positive: higher in bulbar onset)",
    "c9": "C9orf72 expansion carrier (positive: higher in carriers)",
}
TOP_N = 15


def robust_fit(
    predictor: np.ndarray, y: np.ndarray, covariates: pd.DataFrame
) -> dict[str, np.ndarray]:
    """Fit ``y ~ predictor + covariates`` per gene with robust SEs and BH q-values."""
    x = np.column_stack(
        [np.ones(predictor.size), predictor, covariates.to_numpy(dtype=float)]
    )
    beta, se, _ = cluster_ols(x, y, np.arange(predictor.size), 1)
    # One donor per cluster makes the sandwich heteroskedasticity-robust, so the p-value
    # belongs on the residual degrees of freedom of the fit, not on clusters - 1.
    p = 2 * stats.t.sf(np.abs(beta / se), df=x.shape[0] - x.shape[1])
    return dict(beta=beta, se=se, p=p, q=multipletests(p, method="fdr_bh")[1])


def main() -> None:
    """Fit every family genome-wide, with and without composition, and write the outputs."""
    if not ST1.exists():
        print(f"skipping: the NYGC donor table is missing ({ST1})")
        return

    (ds,) = load_dataset("GSE153960", platform="GPL24676", resources_dir=ALS_DIR / "resources")
    meta = ds.meta.loc[ds.y.index]
    als = ds.y.to_numpy() == 1
    meta, expr = meta.loc[als], ds.X.loc[als]

    detected = (expr.to_numpy() > 0).mean(axis=0) >= MIN_DETECT
    expr = expr.loc[:, detected]
    genes = [str(c) for c in expr.columns]
    donor_values = _donor_means(expr, meta["tissue"], meta["subject id"])

    scores = pd.read_csv(DECONV_CSV, index_col=0).drop(columns="group", errors="ignore")
    donor_scores = _donor_means(
        scores.loc[meta.index], meta["tissue"], meta["subject id"]
    )

    st1 = _st1()
    donors = donor_values.index.intersection(st1.index)
    clinical = st1.loc[donors]
    sex_raw = clinical["sex_call"].astype(str).str.strip().str.lower()
    codes, levels = pd.factorize(sex_raw.where(sex_raw.ne("nan")))
    assert len(levels) == 2, f"expected two sex levels, got {list(levels)}"
    base = pd.DataFrame(
        {"age_death": clinical["age_death"].to_numpy(dtype=float), "sex": codes.astype(float)},
        index=donors,
    )
    predictors = pd.DataFrame(
        {
            "duration": np.log(clinical["duration"].to_numpy(dtype=float)),
            "bulbar": clinical["bulbar"].to_numpy(dtype=float),
            "c9": clinical["c9"].to_numpy(dtype=float),
        },
        index=donors,
    )

    table = pd.DataFrame({"gene": genes, "symbol": [ensg_symbols().get(g.split(".")[0], "") for g in genes]})
    counts: dict[str, int] = {}
    for name in FAMILIES:
        usable = predictors[name].notna() & base.notna().all(axis=1)
        rows = donors[usable.to_numpy()]
        counts[name] = len(rows)
        y = donor_values.loc[rows].to_numpy(dtype=np.float64)
        plain = robust_fit(predictors.loc[rows, name].to_numpy(dtype=float), y, base.loc[rows])
        adjusted = robust_fit(
            predictors.loc[rows, name].to_numpy(dtype=float),
            y,
            base.loc[rows].join(donor_scores.loc[rows]),
        )
        table[f"beta_{name}"] = plain["beta"]
        table[f"p_{name}"] = plain["p"]
        table[f"q_{name}"] = plain["q"]
        table[f"beta_{name}_adj"] = adjusted["beta"]
        table[f"q_{name}_adj"] = adjusted["q"]
    table.to_csv(OUT_CSV, index=False)

    core = core_genes(LODO_TXT.read_text())
    lines = [
        "Genes vs disease duration, onset site and C9orf72 status (GPL24676, ALS donors)",
        "=" * 82,
        "Donor level: expression z-scored within tissue, then averaged per donor.",
        "Each family: gene ~ predictor + age at death + sex, robust SEs, BH over all genes.",
        "adj = the same fit plus the seven deconvolution scores, averaged the same way.",
        "",
        f"Genes tested {len(genes)} of {ds.X.shape[1]} (non-zero in >= {MIN_DETECT:.0%} of ALS samples).",
        "",
        "family      donors   genes q<0.05   genes q<0.05 adjusted   meaning",
    ]
    for name, meaning in FAMILIES.items():
        lines.append(
            f"  {name:<9} {counts[name]:6d} {int((table[f'q_{name}'] < 0.05).sum()):12d}"
            f" {int((table[f'q_{name}_adj'] < 0.05).sum()):23d}   {meaning}"
        )

    by_symbol = table.set_index("symbol")
    for name in FAMILIES:
        lines += ["", f"Stable core genes (LODO >= 6/8) vs {name}:",
                  "  symbol             beta            p            q     beta_adj        q_adj"]
        for symbol in core:
            if symbol not in by_symbol.index:
                lines.append(f"  {symbol:<12}  not measured or below the detection filter")
                continue
            row = by_symbol.loc[symbol]
            row = row.iloc[0] if isinstance(row, pd.DataFrame) else row
            lines.append(
                f"  {symbol:<12} {row[f'beta_{name}']:+12.4f} {row[f'p_{name}']:12.3g}"
                f" {row[f'q_{name}']:12.3g} {row[f'beta_{name}_adj']:+12.4f} {row[f'q_{name}_adj']:12.3g}"
            )
        top = table.sort_values(f"p_{name}").head(TOP_N)
        lines += [f"", f"Top {TOP_N} genes by {name} p-value:",
                  "  symbol            gene            beta            q        q_adj"]
        for _, row in top.iterrows():
            lines.append(
                f"  {row.symbol or '-':<12} {row.gene.split('.')[0]:>15} {row[f'beta_{name}']:+12.4f}"
                f" {row[f'q_{name}']:12.3g} {row[f'q_{name}_adj']:12.3g}"
            )
    OUT_TXT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
