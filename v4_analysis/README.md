# V4-Lightweight analysis notebooks — candidate implementation
For the IEEE Access resubmission of *Predicting Wi-Fi Outages Before They Happen*.
This is a new, separate analysis package. It does not change the ns-3 source,
frozen 120-run manifest, or simulation runner. No formal benchmark metrics are included.

## 1. Installation on the ns-3.45 workstation
Extract this ZIP into the ns-3.45 root (it contains the v4_analysis/ directory).

```bash
cd ~/ns-allinone-3.45/ns-3.45
python3 -m venv .venv-v4
source .venv-v4/bin/activate
python -m pip install --upgrade pip
# CPU-only PyTorch first, to avoid unnecessary GPU dependencies:
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r v4_analysis/requirements.txt
cd v4_analysis
python -m unittest -v test_protocol
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
jupyter lab
```

The default data directory is ../runs/v4_lightweight. If needed, set V4_DATA
to the absolute path of the directory containing train/, validation/ and test/.
Leave V4_SMOKE unset for real data. Outputs go to outputs/. All analysis code runs
locally on the workstation. The copied generator is used for auditing only.

## 2. What to run now
01 Data Audit and 02 Feature Engineering can run with incomplete development runs.
They never open test CSVs, and report missing development run IDs/counts.
Run 01 now, then 02 when convenient (avoid simultaneous CPU/memory-intensive ML
work during ns-3). Re-run 01/02 after generation completes. 
03 Baseline Models and 04 CA-HMM Hybrid require all 84 train/validation receipts.
05 Validation Ablation evaluates validation only. Do not execute the commented
freeze cell until the results and protocol have been reviewed.
06 Test Evaluation requires the freeze record and all 36 test receipts, plus
explicit V4_TEST=YES. 07 exports final figures after test evaluation.

For users who prefer terminal-only execution from v4_analysis/:
```bash
python -c 'from workflow import stage1; stage1()'
python -c 'from workflow import stage2; stage2()'
# STOP here until the 84 development runs are complete and the protocol reviewed.
```

## 3. Candidate methodological choices to review before formal training
* Frozen manifest SHA-256: c44b6266b78a7c4247f288e4d8256a135438f123a9c8786601b3dd362bf904b0.
  60 train, 24 validation, 36 test; each run is a whole independent cluster.
  Pilots/calibration excluded from the formal study. Receipts checked for
  identity, CSV hash, structural audit and consistent source/binary hashes.
* Use bin_end_s as the decision time (row t represents t+1 s).
  Primary target: any merged confirmation onset 10–60 s ahead; exclude
  current raw observed outage, initial nine bins and final 60 bins.
  Merge recovery gaps shorter than 10 s only for offline event counting.
  Keep first-passage target disagreement counts; HMM first-passage risk is a
  distinct feature, not assumed equal to the any-onset target.
  Recall includes all merged episodes, including abrupt/unforecastable ones.
* Thresholds selected only on validation for maximum event F1 and maximum recall
  under 10 false alarms per monitored link-day. One-to-one chronological matching
  and 60-s refractory. Also report FA per eligible link-day. Effective lead
  measured from the first missed probe send time rather than confirmation.
  Bootstrap runs as whole clusters, stratified by observed outage presence;
  paired resampling versus the predesignated Hybrid comparator.
* Station-assisted primary model follows V3: ten transformed signals, three
  missingness indicators, four rolling statistics and seven context features
  make 59 window features. A 10-dimensional HMM belief vector and two rule
  scores give 71 hybrid features. All windows trailing, no cross-link data.
  Missingness signals are explicit; no fake measured weak RSSI/SINR.
  Rule missingness uses an explicit standardized penalty, not measured dBm.
  The uplink-only RF + simulated household context comparison uses the three
  AP-observed uplink signals and their missingness; it is NOT a complete
  router-only implementation (probe-derived outage gating and context remain).
  Retry, PHY rate, busy and probe RTT/loss are station-side/assisted in V4.
  Raw mechanism/timing, source ID, treatment variables, future observations
  and audit metadata never enter any feature matrix.
* Context-aware HMM: adapted from V3; diagonal Gaussian masked likelihood,
  four states, initial severity ordering (not constrained monotonically after
  EM), soft training label anchor, shared emission shift, fixed ridge 10,
  one restart, at most 20 EM iterations, explicit convergence trace in model.
  HMM E/T/both compared on validation using their risk heads; homogeneous and
  unsupervised comparisons. At future steps time and scheduled backup derived
  from the ns-3 schedule; other context held at current value.
* Lightweight choices made for this workstation: fixed RF 100 trees, CPU
  XGBoost 150 trees, GRU hidden size 16 / 8 epochs, negative cap 100,000,
  all positives retained, seed 42, one worker. These are V4 candidates, not
  exact V3 hyperparameter replication; adjust only during development and
  document any changes. Risk head uses class-balanced logistic regression.
  HMM trained on all sequences, so formal runtime may still be substantial.
* Ablations: RF, RF + beliefs, RF + rules, full hybrid; window RF without
  direct context; homogeneous HMM, CA-HMM variants and unsupervised HMM.
  This is not yet a full AP deployment/mitigation experiment; timing, ARM
  benchmarking and any further reviewer-specific experiments remain separate.
* Model scoring and evaluation are separate. Freeze hashes code, manifest,
  development data, models and threshold files; after freeze do not modify
  them. The marker is a process safeguard, not cryptographic access control.
  Stage 6 checks test source/binary against the frozen development receipt.
  Test files are not read by stages 1–5. A new revision requires a separate
  analysis directory; never tune after inspecting test metrics.

## 4. Validation status
Core pipeline integration exercised using the existing 5 pilot traces in isolated
V4_SMOKE=1 mode (2 train, 2 validation, 1 mock test), with reduced RF and EM settings.
This is an engineering check only, not a valid benchmark. Four protocol unit tests
cover forecast boundaries, retrospective merging, causal windows, refractory
alarms, effective lead and paired bootstrap. XGBoost, CPU GRU and numba-accelerated
full EM were not executable in the assistant environment; they have implementation
code and dependency guards but must be verified locally. Pilot-mode allows optional
XGBoost/torch omission, formal mode fails if they are missing. Formal performance,
peak RAM, runtime and convergence on the complete benchmark are not yet verified.
The plotting notebook exports vector PDF and 600-dpi PNG; final layout will need
inspection on actual results. No pilot models, mock results or pilot files are
included in the delivery package.
