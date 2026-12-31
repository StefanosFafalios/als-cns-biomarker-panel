# ALS Biomarker Discovery — Reproducibility

This folder contains everything needed to reproduce the figures, tables, and
statistics in the accompanying manuscript and supplementary, starting from
public GEO/SRA inputs.

```
reproduce/
├── README.md                  # this file
├── FIGURE_MANIFEST.md         # figure / table -> producing script mapping
├── environment_als.yml        # conda environment (Python 3.13, LightGBM 4.5, etc.)
├── download_geo_data.sh       # one-shot GEO downloader (-> ../resources/)
├── download_synapse_pineda.py # Pineda 2024 cortex atlas from Synapse (free account, token)
├── quantify_srp064478.sh      # Salmon quantification for SRP064478 (~1 h, optional)
├── run_all.sh                 # top-level entry point — runs every step
└── logs/                      # per-step stdout/stderr written here at runtime
```

## Quick start

```bash
# 1. Build the conda environment (Python 3.13, LightGBM, SHAP, gseapy, ...)
conda env create -f reproduce/environment_als.yml
conda activate als-cns-panel

# 2. Download GEO and ArrayExpress data (~3 GB)
bash reproduce/download_geo_data.sh

# 3. Optionally quantify SRP064478 with Salmon (~1 h; needed for Step 22)
bash reproduce/quantify_srp064478.sh

# 3b. Place the two single-nucleus .h5 cortex cohorts (GSE219280, GSE212630)
#     under ../resources/<GSE>/suppl/ — see Provenance. Steps 31/32 skip without
#     them, but step 41a and the drug steps that read it (07, 07c, 27k) need them.

# 3c. Optional: the Pineda 2024 cortex atlas (Synapse syn51105515; free account and a
#     Personal Access Token in ~/.synapseConfig or $SYNAPSE_AUTH_TOKEN). Steps 41d/41f/41g
#     skip without it. They supply the cortex-atlas paragraph, its per-cell table and the
#     cell-type composition test that the vascular claim is bounded by. 41g reads 41f's
#     cached pseudobulk, so it costs seconds once 41f has run. It writes one row per
#     denominator, non-neuronal and vascular-only, so filter pineda_composition.csv on the
#     `denominator` column; the vascular-only rows are mostly flagged NOT TESTABLE, because
#     a vascular nuclei floor leaves motor cortex with no control donors.
python reproduce/download_synapse_pineda.py

# 3d. No action needed for step 43 (Project MinE rare-variant burden). It downloads two
#     open-access supplementary tables of Hop et al. 2026 (10.1038/s41588-026-02535-9)
#     into a projectmine_data/ folder beside the analysis scripts on first run and reuses
#     them after that. No data use agreement and no individual-level genetic data are
#     involved. Delete that folder to force a fresh download.

# 3e. No action needed for step 44 (MAGMA common-variant association) either, but it is
#     the one step with a large first run. It downloads the MAGMA v1.10 binary, MAGMA's
#     build 37 gene locations, the 1000 Genomes phase 3 European reference and the
#     European-ancestry ALS summary statistics (GWAS Catalog GCST90027164) into a
#     magma_data/ folder beside the analysis scripts: about 700 MB downloaded and 4.9 GB
#     once unpacked, so leave that much free. All four are open access and no data use
#     agreement or individual-level genotype is involved. The MAGMA binary may not be
#     redistributed under its licence, which is why the step fetches it rather than
#     shipping it. Each MAGMA call is skipped when its output is already present, so an
#     interrupted run resumes instead of repeating the gene analysis. Delete the folder
#     to force a fresh download.

# 3f. No action needed for step 45 (positive control) and no new data, but note it is the
#     one step that rebuilds the feature space from the raw counts instead of reading
#     lgbm_prefilter_X.npy, because that cache has the established ALS genes already
#     removed. It therefore holds the full 874 x 58,929 matrix in memory and wants about
#     9 GB; cap it accordingly on a smaller machine. It needs step 01b and the
#     contamination pool to have run.

# 3g. No action needed for step 46 (protein-level check): it downloads a 10 MB
#     supplementary spreadsheet from the publisher into proteomics_data/ beside the
#     analysis scripts and skips the download when the file is already there. It needs
#     nothing else from the pipeline, because it reads only the panel files and the
#     published proteome, so it can be run on its own at any point. Delete the folder to
#     force a fresh download.

# 3h. No action needed for step 47 (biofluid lookup): it downloads two supplementary
#     spreadsheets into fluid_proteomics_data/ beside the analysis scripts and skips the
#     download when they are present. Like step 46 it needs nothing else from the
#     pipeline and can be run on its own. Delete the folder to force a fresh download.

# 4. Run all manuscript-cited analyses (several days end-to-end on a single 24-core box;
#    step 24e alone takes ~26 h or more)
bash reproduce/run_all.sh

# 5. Compare the regenerated *_statistics.txt files with the paper. FIGURE_MANIFEST.md
#    names the file behind every figure and table.
```

Step 99 (the staleness audit) runs last and lists any output older than the panel
definition it depends on. Step 24 is listed by design, because 24a rewrites the panel
after 24 runs.

## The critical panel is defined in exactly one place

`panel_critical.csv` is the single source of truth for panel membership. It is
written by step **24a** (`greedy_significance_stop.py`) and read by every
downstream script through `utils.critical_panel_symbols()`,
`critical_panel_features()`, `load_critical_panel()`, and
`critical_panel_directions()`. No script hardcodes gene lists, panel size, or
up/down direction of effect.

Two consequences when resuming a partial run:

- Step 24a is **load-bearing**. `run_all.sh from 25` onwards assumes
  `panel_critical.csv` already exists; if it does not, those steps fail fast with
  a pointer back to 24a rather than silently using stale membership.
- Panel size is *derived*, never a constant. Changing the non-inferiority margin
  in `greedy_significance_stop.py` changes membership, and every figure, caption
  and table regenerates to match without further edits. Read the size with
  `utils.critical_panel_size()` and the label with `critical_panel_label()`;
  `test_critical_panel_label.py` fails the build if any script types it out
  instead. (This bullet itself said "not fixed at 15 in perpetuity" until
  2026-08-10, months after the panel became 18 — the literal it warns against,
  in the document warning against it.)

The same rule covers derived *values*, not just membership: the core panel's
within-cohort CV AUC comes from `utils.panel25_cv_auc()`, which reads the
incremental curve at k = `utils.CORE_PANEL_SIZE`. It was a hardcoded `0.9621` in four scripts and
reached the abstract one full run after the pipeline started producing 0.9611.

## Run modes

`run_all.sh` accepts three optional modes. It is the only runnable pipeline definition in
this repository — targeted reruns use `only` rather than a second script:

| Mode | Command | Effect |
|---|---|---|
| Full (default) | `bash run_all.sh` | Runs everything end-to-end. |
| Fast | `bash run_all.sh fast` | Skips Step 2 — needs `src/lgbm_prefilter_X.npy` and `src/lgbm_prefilter_names.txt` (~160 MB, not tracked). All downstream steps still rerun. |
| Resume | `bash run_all.sh from 24` | Skips every step above step `24` in the file, then runs the rest. The argument is a step ID such as `24` or `02c`; an unknown ID stops with an error. |
| Subset | `bash run_all.sh only 24a 25 07` | Runs **only** the listed step IDs, still in file order. Use after a bug fix invalidates part of the pipeline. This exists so a targeted rerun never needs a second script with its own copy of the dependency graph — `run_all.sh` is the only runnable pipeline definition in the repo. |

### Two gotchas when rerunning part of the pipeline

**The file does not run in numeric order.** Steps 24--24e, for example, sit above 03b, 04 and 06.
`from` follows file order: it starts at the step you name and runs everything below it. To resume
after an interruption, name the step that was interrupted.

**`only` matches the step ID prefix before the first underscore.** `only 24a`
is correct; `only 24a_greedy_signif_stop` matches nothing, and because no step
matches, the run prints "All steps completed" in under a second and exits 0.
A silent no-op looks exactly like a successful run — check the log count.

### Step 24a caches its scoring

`greedy_significance_stop.py` separates expensive scoring from cheap reporting. If
`greedy_significance_stop.csv` already contains every panel size it reuses those scores and
regenerates the report in seconds; scoring from scratch takes about 20 minutes. The cache is
reused only if it matches the current step 24 trimming path (same genes and scores at every
size). To be safe, **set `GREEDY_STOP_REFIT=1` to force a full refit** whenever the model, the
cohorts, or the core panel change:

```bash
GREEDY_STOP_REFIT=1 python greedy_significance_stop.py
```

Each step writes outputs to `src/` alongside the script
(figures as `.png`, statistics as `.txt`, CSV tables as `.csv`) and logs to
`reproduce/logs/<step_id>.log`.

## Checking for stale outputs

Step 99 runs `panel_staleness_audit.py`, which flags any analysis output older than the
`panel_critical.csv` it depends on. It resolves the dependency by AST — direct readers of the
`utils` panel accessors, plus anything that transitively imports one — rather than by grepping
for gene symbols, because three separate rounds of stale results in this study were missed by
symbol-based greps. Run it on its own at any time:

```bash
python panel_staleness_audit.py
```

A clean tree prints no `STALE` rows. Two other flags exist so that permanent,
un-actionable rows do not train you to ignore the column that matters:

| flag | meaning |
|---|---|
| `n/a` | keyed to the core panel (`lgbm_core25_panel.csv`); a critical-panel redefinition does not affect it |
| `expl` | exploratory script that `run_all.sh` never invokes, so it is permanently older than `panel_critical.csv` |
| `?` | the script produces no artefact at all (only `panel_staleness_audit.py` itself should ever show this) |

Pipeline membership for the `expl` flag is derived by parsing `run_all.sh`, not
kept as a second list — adding or retiring a step needs no edit to the auditor.
Artefacts are located both by name prefix *and* by the filenames a script names
in its own source, because four steps write outputs not named after themselves
(`explainability_figures` → `explainability_covariates.png`, and similar) and
were silently unauditable — reported `?` rather than a freshness verdict — until
2026-08-10. **A `?` on anything other than the auditor itself means the audit
cannot see that step, not that the step is fine.** `STALE` means "prove this was rerun", not
"this is definitely wrong": transitively importing a panel-aware module is not the same as
depending on panel *membership*, so the report prints the import chain for each row.

## Rebuilding the PDFs

After `run_all.sh` finishes, regenerate the PDFs:

```bash
cd src/manuscript
python build_plos_variants.py          # derive the two PLOS files from manuscript.tex
for pass in 1 2; do                    # 2 passes each for xr cross-refs
  for f in supplementary manuscript manuscript_plos manuscript_plos_preview; do
    xelatex -interaction=nonstopmode "$f.tex"
  done
done
```

Then export the submission figures:

```bash
python export_plos_figures.py     # -> plos_submission/Fig1.tif ... Fig4.tif
```

PLOS is the submission target. `manuscript_plos.pdf` is deliberately
figure-free and is submitted alongside the numbered TIFFs; `manuscript_plos_preview.pdf`
embeds the figures for review only and is not submitted. The exporter reads
figure order from the preview document (so numbering follows first citation
automatically), flattens transparency onto white, and enforces PLOS's 300 dpi and
2.63--7.5 inch width limits, downscaling anything wider.

**`manuscript_plos.tex` and `manuscript_plos_preview.tex` are generated, not
edited.** They are `manuscript.tex` plus six PLOS-specific transformations
(`lineno`/`setspace`, the PLOS title block, `\linenumbers`, supplementary
cross-refs rewritten to the "S1 Appendix" convention, `Figure~\ref{fig:...}`
rewritten to PLOS's "Fig N" style, and figures stripped for the submission
variant). Editing them directly is how they previously drifted a
month behind the main manuscript; run `build_plos_variants.py` after any change
to `manuscript.tex` instead. Every substitution in that script asserts an
expected count, so a partial rewrite fails loudly rather than shipping.

`xelatex` (not `pdflatex`) is required because `supplementary.tex` uses Unicode
glyphs (★, ▲, ✓) in figure captions. Two passes per document are required
because `manuscript.tex` and `supplementary.tex` cross-reference each other via
the `xr` LaTeX package (`\externaldocument{...}` in each preamble).

## Step layout

`run_all.sh` is grouped into sections A–P by pipeline stage. The manuscript
(2026-10-23 rewrite) draws on these steps:

| Manuscript section | Steps |
|---|---|
| 3.1 Discovery and the 50-gene panel | 02, 02c, 02d, 03, 30b, 30c |
| 3.2 The 50-gene panel in nine external datasets | 04, 05, 05b, 22, 30a, 40, 24b, 24d |
| 3.3 Trimming, the critical panel and the stable core | 24, 24a, 24c, 24e, 27j, 27l |
| 3.4 Core genes: bulk direction, donor covariates, other diseases | 42, 38a (gated), 35a |
| 3.5 Composition, per-cell change, spatial, cortex atlas | 11, 11a, 11b, 11c, 41, 41a, 41b, 41c, 41d, 41e, 41f |
| 3.6 Specificity and clinical correlates | 10, 35, 38 (gated) |
| 3.7 Drug direction, connectivity-map screen, substitutes | 07, 07ac, 07c, 07d, 27j, 27k (07 tiers on 41c, so it runs after it) |
| Supplement: robustness, blood, context | 21, 21a, 28, 28aa, 28c, 14, 06, 07a, 08, 15a, 15b |

See `FIGURE_MANIFEST.md` for a per-figure / per-table lookup table mapping
manuscript artifacts to producing scripts.

## Dependencies on external services

Several steps query external APIs and require network access at runtime.
For reproducibility under API drift, all API calls log the response payload
to `reproduce/logs/<step_id>.log`.

| API | Used by | Notes |
|---|---|---|
| Enrichr | pathway_ora.py, upstream_regulators.py, cmap_direction_screen.py | Pathway ORA, TF inference, LINCS L1000 gene-set libraries (cached in resources/LINCS) |
| DGIdb v5 (GraphQL) | drug_targets.py, drug_targets_surrogates.py, druggable_replacement_targets.py | Drug-target interaction database |
| OpenTargets (GraphQL) | drug_targets.py, drug_targets_surrogates.py | Tractability / neurodegeneration disease scoring |
| MyGeneInfo | annotate_core25.py, cross_cohort_substitution.py, replaceability_figures.py, adaptive_panel_validation.py | Symbol / biotype resolution |
| STRING v12 (REST) | string_network.py | Protein-protein interaction network |
| GTEx v8 (REST) | shap500_artifact_audit.py, gtex_tissue_specificity.py | Per-tissue expression baselines |

## Provenance

| Item | Role | Source | Fetched by |
|---|---|---|---|
| GSE153960 (training + GPL16791) | discovery + held-out platform | NYGC ALS Consortium, GEO | `download_geo_data.sh` |
| GSE76220 (lumbar SC LCM) | external CNS validation | GEO | `download_geo_data.sh` |
| GSE122649 (motor cortex) | external CNS validation | GEO | `download_geo_data.sh` |
| SRP064478 (cervical SC) | external CNS validation | SRA | `quantify_srp064478.sh` (Salmon) |
| GSE234297 (blood) | negative control (peripheral) | GEO | `download_geo_data.sh` |
| GSE67196 (regional ALS) | regional scoring | GEO | `download_geo_data.sh` |
| GSE125583 (Alzheimer's, fusiform gyrus) | cross-disease specificity | GEO | `download_geo_data.sh` |
| GSE13162 (FTLD-TDP) | cross-disease specificity | GEO | `download_geo_data.sh` |
| GSE64810 (Huntington's, BA9) | cross-disease specificity | GEO | `download_geo_data.sh` |
| GSE68719 (Parkinson's, BA9) | cross-disease specificity | GEO | `download_geo_data.sh` |
| GSE255683 (lumbar SC, RNA-seq) | independent validation | GEO | `download_geo_data.sh` |
| GSE287256 (cervical SC, RNA-seq) | independent validation | GEO | `download_geo_data.sh` |
| GSE287257 (cervical SC, snRNA-seq; GSE287256 donors) | spinal-cord cell-type localisation | GEO | `download_geo_data.sh` |
| GSE26927 (Illumina arrays; ALS cervical SC + AD/PD/HD/MS/SCZ arms) | independent validation + specificity | GEO | `download_geo_data.sh` |
| E-MTAB-8635 (spinal cord, Agilent, raw GenePix) | independent validation | ArrayExpress | `download_geo_data.sh` |
| E-MTAB-2325 (motor cortex, Agilent; 35 donors shared with E-MTAB-8635) | independent validation | ArrayExpress | `download_geo_data.sh` |
| GSE190442 (healthy adult spinal-cord snRNA atlas) | reference cell typing (41c) | GEO | `download_geo_data.sh` |
| GSE288365 (ALS and control cervical SC, Visium) | spatial check (41b) | GEO | `download_geo_data.sh` |
| syn51105515 (Pineda 2024 motor/prefrontal cortex atlas) | cortex per-cell (41d, 41f) | Synapse, free account | `download_synapse_pineda.py` |
| GSE219280 (C9ALS snRNA, ~4.6 GB) | per-cell validation (step 31) | GEO, **manual** | — see below |
| GSE212630 (non-C9 snRNA, ~1 GB) | per-cell validation (step 32) | GEO, **manual** | — see below |

The two single-nucleus cohorts are per-GSM supplementary `.h5` matrices that
`download_geo_data.sh` does not fetch. Place them in
`resources/GSE219280/suppl/` and `.../GSE212630/suppl/`
respectively (filenames as served by GEO). Steps 31 and 32 are **gated on those
files being present** and are skipped with a message otherwise, so a run without
them completes rather than aborting; the manuscript's per-cell FCN3 result comes
from these two steps and will simply be absent.
| Software | Python 3.13, LightGBM 4.5+, SHAP 0.52+, scikit-learn 1.5+ (full pin list in `environment_als.yml`) |
