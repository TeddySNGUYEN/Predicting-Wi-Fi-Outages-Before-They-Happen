# V4 Stage 5B — one targeted, exploratory refinement round

This is an additive patch for the existing `v4_analysis` directory. It does not
replace the simulator, manifest, original model files, thresholds, core Python
modules, or existing notebooks. No new simulation or HMM fitting is needed.
The three additions are motivated by the initial validation results, so identify
them as post-initial-validation exploratory variants in the paper. Keep the original
hybrid and all other results, even if a new candidate does not improve performance.

## Install and run on Ubuntu

From the directory where v4_analysis is already installed (assumes Downloads):

```bash
cd ~/Downloads/v4_analysis
unzip ~/Downloads/CA_HMM_WiFi_V4_Stage5B_Refinement.zip
source ~/ns-allinone-3.45/ns-3.45/.venv-v4/bin/activate
export V4_DATA="$HOME/ns-allinone-3.45/ns-3.45/runs/v4_lightweight"
unset V4_SMOKE V4_FREEZE V4_TEST
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m py_compile refinement.py
nohup python -u -c "from refinement import refine; refine()" > v4_refinement.log 2>&1 &
tail -f v4_refinement.log
```

Alternatively, open 05B_V4_Hybrid_Refinement.ipynb in Jupyter using the WiFi V4
kernel; run only the non-commented cells. Do not run both methods simultaneously.

The code reads verified TRAIN/VALIDATION only and checks hashes of original
artifacts. It refuses to refine if the original freeze exists, test artifacts
exist, or outputs of a prior refinement exist. It reuses the original
training-only scaling, exact sampled rows (same seed/cap), CA-HMM and homogeneous
HMM parameters, RF/LR settings, window/history, eligibility, threshold search
and event metrics. It does not fit or select anything using test data.

The three variants are:
- CA-HMM + LR: original selected CA-HMM beliefs + 59 window features + 2 rules;
  class-balanced logistic regression replaces RF. 71 features.
- CA-HMM + RF (indirect context only): same as original Hybrid, but remove the
  seven explicit context window columns. Context remains in the latent HMM;
  not a fully context-free model. 64 features.
- HMM + RF (homogeneous latent): same original window/context and rules, but use
  the existing homogeneous HMM beliefs rather than CA-HMM. 71 features.

Original Hybrid remains the prespecified primary comparator. The best exploratory
candidate by validation event F1 is recorded descriptively, not silently promoted.
All three exploratory candidates must remain in the combined test comparison.
No further tuning after this round is planned. No guaranteed improvement.

After completion, export these four small files:
```bash
zip -j ~/Downloads/WiFi_V4_Refinement_Results.zip \
    outputs/refinement_validation.csv \
    outputs/validation_extended.csv \
    outputs/refinement_protocol.json \
    outputs/latent_selection.csv
```
Share them before freezing. Keep trained models and original artifacts locally.
No new simulation until we agree on the final protocol.

## Later only: freeze and evaluate

Do not execute these commands until review is complete.
Use `V4_FREEZE=YES python -c 'from refinement import freeze_all; freeze_all()'`
instead of the original freeze command. This produces both freeze.json and
refinement_freeze.json; it cryptographically checks artifact contents and code/data
identity, although this is a local process safeguard rather than access control.
Generating the test set still requires the existing runner's test flag.
After all 36 test receipts are available, use
`V4_TEST=YES python -u -c 'from refinement import test_extended; test_extended()'`
or 06B_V4_Extended_Test_Evaluation.ipynb (not both, and not the original Notebook 06).
This evaluates all original + three refinement variants with fixed thresholds,
paired whole-run cluster bootstrap and the original Hybrid as reference. It
writes the established test output filenames expected by Notebook 07 and refuses
to overwrite existing test results. All test results are descriptive/confirmatory
for the original prespecified comparisons, exploratory for the three additions.

Stage 5B does not change the underlying CA-HMM training; the selected variant
reached the original 20-iteration cap. Report this, rather than claiming
convergence without checking. Formal predictive performance and time on the full
development dataset remain to be verified. Integration testing uses only separate
pilot smoke artifacts, reduced model settings and no actual held-out data.
