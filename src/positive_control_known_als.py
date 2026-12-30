"""Does the pipeline recover established ALS genes when the exclusion is switched off?

Item D of ``research_plan.md``, and the one check a referee is most likely to ask for.
Every other step reports what the pipeline found after ``known_als_exclusion.csv`` removed
the established ALS genes. None of them shows that the pipeline would have found those
genes in the first place, and without that the panel rests on a method whose sensitivity
has never been demonstrated.

The design changes exactly one thing. The feature space is rebuilt from the raw counts
with the same compartment regression and the same zero-variance and contamination
filtering the study used, and then the known-ALS exclusion alone is left out. The
contamination pool is still dropped, because that is quality control and not the
hypothesis under test. Selection then runs through the same discovery steps on the same
donor-grouped folds with the same selected hyperparameters, so any difference in what
comes out is attributable to the exclusion and to nothing else.

Why this is the ranking-only form of item D. The plan's original wording was a full rerun
including both Bayesian searches, roughly 18 hours. The searches tune hyperparameters;
they are not what recovers a gene. Since the project already requires every reported
number to use ``utils.SELECTED_LGBM_PARAMS``, the control reuses those parameters and
reruns selection only. One caveat travels with that choice and is stated in the output:
the parameters were tuned on the feature space with the exclusion *on*. For a positive
control this is conservative rather than generous, because recovering the established
genes with parameters tuned in their absence is the harder result, not the easier one.

What counts as success is fixed before the run and not after it. The statistic is the
number of established ALS genes among the top 500 of the discovery ranking, against the
hypergeometric expectation for the same number of draws from the same feature space. A
null here would mean the pipeline cannot find the genes everyone agrees are there, which
would undercut the panel. A clear excess means the selection is sensitive to real ALS
biology, and the panel is then what that same machinery found once the known genes were
removed.

This step never licenses presenting an established gene as novel. Its genes are the
positive control and are excluded from every panel upstream.

Writes ``positive_control_known_als.csv`` and
``positive_control_known_als_statistics.txt``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.model_selection import StratifiedGroupKFold

SCRIPT_DIR = Path(__file__).parent
ALS_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(ALS_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from lgbm_iterative_pipeline import (  # noqa: E402
    _apply_constant_remover,
    _ctd_decontaminate,
    _load_raw,
    _resolve_contamination_pool,
    known_als_features,
)
from nested_panel_cv import FOLDS, TOP_SFM, _discover  # noqa: E402
from utils import CORE_PANEL_SIZE, load_dataset  # noqa: E402

OUT_CSV = SCRIPT_DIR / "positive_control_known_als.csv"
OUT_TXT = SCRIPT_DIR / "positive_control_known_als_statistics.txt"
SEED = 42  # the discovery fold seed, so the folds match the rest of the study
TOP_SMALL = CORE_PANEL_SIZE  # the second cut reported, matching the published panel size
# Mendelian ALS genes, reported separately from the rest of the control set. They answer a
# different question: whether a causal coding gene also changes its bulk mRNA level in
# end-stage tissue, which it need not do. Kept explicit so the contrast is never lost.
MENDELIAN = ("SOD1", "TARDBP", "C9orf72", "FUS", "TBK1", "KIF5A", "NEK1", "UNC13A",
             "OPTN", "VCP", "SQSTM1", "PFN1", "ANG", "CHMP2B", "SETX", "MATR3", "ATXN2")


def build_feature_space() -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Rebuild the discovery feature space with the known-ALS exclusion left out.

    Every other filter the study applied is kept, so the known-ALS genes are the only
    difference from ``lgbm_prefilter_X.npy``.

    Returns:
        ``X``, ``y``, ``groups`` (donor ids) and the feature names.
    """
    X_log, y, names = _load_raw()
    X = _ctd_decontaminate(X_log, names)
    X, names = _apply_constant_remover(X, names)
    X = X.astype(np.float32)

    pool, _ = _resolve_contamination_pool({n.split(".")[0]: n for n in names})
    keep = [i for i, n in enumerate(names) if n not in pool]
    X, names = X[:, keep], [names[i] for i in keep]

    (ds,) = load_dataset("GSE153960", platform="GPL24676",
                        resources_dir=ALS_DIR / "resources")
    groups = ds.meta.loc[ds.y.index, "subject id"].to_numpy()
    print(f"  exclusion off: {X.shape[1]} candidate genes, "
          f"{len(known_als_features(names))} of them established ALS genes", flush=True)
    return X, y, groups, names


def recovery(ranked: list[str], known: frozenset[str], n_candidates: int,
             cut: int) -> dict[str, float]:
    """Count established ALS genes in the top ``cut`` and test it against chance.

    Args:
        ranked: Discovery ranking, best first.
        known: Established ALS features present in the feature space.
        n_candidates: Size of the feature space drawn from.
        cut: How many top-ranked genes to count.

    Returns:
        The observed count, the expectation under the hypergeometric null, the fold
        enrichment and the one-sided p-value.
    """
    top = set(ranked[:cut])
    hit = len(top & known)
    expected = cut * len(known) / n_candidates
    return {"cut": cut, "observed": hit, "expected": expected,
            "fold_enrichment": hit / expected if expected else float("nan"),
            "p": float(hypergeom.sf(hit - 1, n_candidates, len(known), cut))}


def main() -> None:
    """Run the control on all samples and on donor-grouped folds, then report."""
    X, y, groups, names = build_feature_space()
    known = known_als_features(names)
    if not known:
        raise RuntimeError("no established ALS genes in the feature space; "
                           "the exclusion was not actually switched off")

    print("full-data discovery, exclusion off", flush=True)
    full_ranked = _discover(X, y, names)

    # The same folds the rest of the study uses, so a donor never spans train and test.
    fold_ranked = []
    splitter = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=SEED)
    for fold, (tr, _) in enumerate(splitter.split(X, y, groups)):
        print(f"fold {fold}: {len(tr)} training samples", flush=True)
        fold_ranked.append(_discover(X[tr], y[tr], names))

    cuts = [recovery(full_ranked, known, len(names), c)
            for c in (TOP_SMALL, TOP_SFM)]

    # one row per established gene that any ranking reached, with where it placed
    pos = {f: i + 1 for i, f in enumerate(full_ranked)}
    rows = []
    for feat in sorted(known):
        folds_hit = sum(feat in set(r[:TOP_SFM]) for r in fold_ranked)
        if feat not in pos and not folds_hit:
            continue
        rows.append({"feature": feat, "rank_full": pos.get(feat),
                     "in_top_50_full": feat in set(full_ranked[:TOP_SMALL]),
                     "folds_in_top_500": folds_hit, "n_folds": FOLDS})
    res = pd.DataFrame(rows).sort_values(
        ["rank_full", "folds_in_top_500"], ascending=[True, False], na_position="last")

    from lgbm_top500_final_analysis import _resolve_symbols
    known_sym = _resolve_symbols(sorted(known))
    if not res.empty:
        res.insert(1, "symbol", [known_sym.get(f, f) for f in res.feature])
    res.to_csv(OUT_CSV, index=False)

    present = {s for f, s in known_sym.items() if s in MENDELIAN}
    recovered = set(res.symbol) & present if not res.empty else set()

    lines = [
        "Positive control: discovery with the known-ALS exclusion switched off",
        "=" * 70,
        f"{len(y)} samples, {len(set(groups))} donors, {len(names):,} candidate genes "
        f"after the study's other filters, {len(known)} of them established ALS genes.",
        "Selection is the study's own discovery steps with utils.SELECTED_LGBM_PARAMS;",
        "only the known-ALS exclusion was removed, and the contamination pool was not.",
        "",
        "Recovery against the hypergeometric null (success criterion fixed in advance):",
        f"  {'cut':>6}{'observed':>10}{'expected':>10}{'fold':>8}{'p':>12}",
    ]
    for c in cuts:
        lines.append(f"  {int(c['cut']):>6}{int(c['observed']):>10}{c['expected']:>10.2f}"
                     f"{c['fold_enrichment']:>8.1f}{c['p']:>12.3g}")

    lines += ["", f"Established ALS genes reaching the top {TOP_SFM} of a ranking "
                  f"({len(res)} of {len(known)}):",
              f"  {'symbol':<12}{'rank':>7}{'top50':>7}{'folds/{}'.format(FOLDS):>10}"]
    for r in res.itertuples():
        rank = "-" if pd.isna(r.rank_full) else f"{int(r.rank_full)}"
        lines.append(f"  {r.symbol:<12}{rank:>7}{'yes' if r.in_top_50_full else '':>7}"
                     f"{int(r.folds_in_top_500):>10}")

    lines += [
        "",
        "Mendelian ALS genes, reported separately because they answer a different",
        f"question: {len(present)} of {len(MENDELIAN)} are in the feature space and "
        f"{len(recovered)} reach a top {TOP_SFM}.",
        "  " + (", ".join(sorted(recovered)) if recovered
                else "none, and this is the expected result rather than a failure"),
        "A causal coding mutation need not change that gene's bulk mRNA level in",
        "end-stage tissue, so a responder-detecting pipeline is not expected to rank it.",
        "What the pipeline recovers instead is the established ALS tissue-response",
        "genes, which is the sensitivity the panel actually depends on.",
    ]

    worked = all(c["p"] < 0.05 for c in cuts)
    lines += [
        "",
        ("The control passes: established ALS genes are recovered well above chance at "
         "both cuts," if worked else
         "The control does NOT pass at both cuts, which is a finding about the method "
         "and must be reported as one,"),
        ("so the selection is sensitive to real ALS biology and the panel is what the "
         "same machinery found once those genes were removed." if worked else
         "because the panel rests on this machinery being able to find known disease "
         "genes."),
        "",
        "Read with two limits. The hyperparameters were tuned on the feature space with",
        "the exclusion on, which makes this the harder test rather than the easier one.",
        "And recovering a known gene here is never licence to present it as novel: these",
        "genes are the control and are excluded from every panel upstream.",
        "",
        "The two halves of this result belong together. The pipeline detects genes that",
        "respond in diseased tissue and not genes that cause the disease, which is the",
        "same conclusion steps 43 and 44 reach from rare and common variants. Quote the",
        "Mendelian line whenever the recovery line is quoted.",
    ]
    OUT_TXT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
