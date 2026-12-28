# V4-Lightweight: Wi-Fi Outage Prediction Benchmark

This directory contains the revised simulation benchmark and
analysis pipeline for:

**Predicting Wi-Fi Outages Before They Happen:
A Hybrid Latent-State Pipeline and Simulation Benchmark
for Smart-Home IoT Networks**

## Experimental Design

- Simulator: ns-3.45
- Independent simulation runs: 120
- Training runs: 60
- Validation runs: 24
- Held-out test runs: 36
- Stations per run: 8
- Telemetry resolution: 1 second
- Prediction lead time: 10–60 seconds

The benchmark includes five simulation mechanisms:

1. Gradual AP transmit-power reduction
2. Co-channel interference
3. Link obstruction
4. Abrupt AP shutdown
5. Reference operation

The benchmark is simulation-based and does not claim
validation on physical residential routers.

## Repository Structure

| Directory | Description |
|---|---|
| v4_stage1 | ns-3 scenario, run generator and frozen manifests |
| v4_analysis | Python implementation and analysis notebooks |
| v4_results | Evaluation results and model-freeze records |
| v4_figures | Publication figures in PDF and PNG formats |
| v4_data | Nine held-out power-ramp traces for directional analysis |

The original V3 implementation is retained for version
traceability.

## Prediction Methods

The benchmark evaluates rule-based, statistical, machine-learning
and temporal predictors, including:

- Threshold rules and EWMA
- Logistic regression
- Random forest
- XGBoost
- GRU
- HMM and context-aware HMM variants
- Hybrid latent-state fusion
- Exploratory hybrid refinements

## Simulation Setup

Install ns-3.45 and copy the v4_stage1 directory
into the ns-3 root directory.

Copy smart-home-wifi-v4.cc into the ns-3 scratch directory,
then build the scenario:

    cp v4_stage1/smart-home-wifi-v4.cc scratch/
    ./ns3 build scratch/smart-home-wifi-v4

Generate the pilot and development runs:

    python3 v4_stage1/generate_runs_v4.py --phase pilot
    python3 v4_stage1/generate_runs_v4.py --phase development

Generate held-out test runs only after model selection,
threshold selection and the evaluation protocol are frozen:

    python3 v4_stage1/generate_runs_v4.py \
        --phase test --confirm-model-frozen

## Analysis Setup

Use Python 3.10 or a compatible environment.

    cd v4_analysis
    python3 -m venv .venv-v4
    source .venv-v4/bin/activate
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install -r requirements.txt

Set V4_DATA to the directory containing the train,
validation and test simulation folders.

Follow the numbered analysis notebooks and the detailed
instructions in v4_analysis/README.md and README_Stage5B.md.

For independent reproduction, use a fresh output directory.
Do not overwrite the original frozen experimental artifacts.

## Publication Figures

The standalone Figure 2 and Figure 3 notebooks reproduce
the frozen event-level evaluation plots.

The 07A notebook generates the directional telemetry analysis
for Figures 4–6. Set V4_RAMP_DATA to the path of
v4_data/WiFi_V4_PowerRamp_Test.zip before running the notebook.

## Evaluation

- Event-level precision, recall and F1
- False alarms per monitored link-day
- Effective warning lead time
- Run-cluster bootstrap confidence intervals
- Paired predictor comparisons
- Mechanism-specific evaluation
- Latent-state and feature ablations

Operating thresholds were selected using validation data.
The test split consists of independent held-out runs.

## Reproducibility

The frozen manifests, evaluation tables and model-freeze
records are provided with the source code.

The directional telemetry archive includes the original
simulation receipts and CSV integrity hashes.

The complete 120-run dataset and frozen trained model artifacts
are separate from the lightweight Git repository.

## Limitations

This study evaluates outage prediction in simulated smart-home
networks. It does not establish real-router deployment feasibility,
intervention effectiveness or generalisability to physical networks.

## Authors

Sam Nguyen-Xuan and Daehee Kim
