# CA-HMM Wi-Fi V4-Lightweight — Stage 1 candidate (ns-3.45)

## Important scientific correction
The supplied V3 C++ scenario attaches StaSnifferRx to the station PHY and checks transmitting AP MAC. Its rssi_dbm and snr_db are **station-side downlink** decoded-frame measurements (not AP-side uplink as stated in the submitted manuscript). V4 preserves these legacy fields and additionally exports specifically AP-side decoded uplink data MPDU RSSI/SINR/counts. Downlink AP frames may include beacons and frames decoded from the AP but not necessarily individually addressed to the monitoring station. Uplink and downlink counts/averages therefore have different frame inclusion criteria. Verify exact source commit for submitted outputs before correcting manuscript and re-analyse original trace direction or regenerate original scenario with the AP hook. Do not describe station-side observations as AP-only telemetry. In the original V3 data, AP uplink RSSI/SINR cannot be inferred from station downlink observations; this reviewer analysis requires V4 or targeted re-simulation.

## Installation (from ns-3.45 root)
Extract the new zip into the ns-3 root; keep v4_stage1 and original v4_lightweight directories separate. The manifest is the same frozen Stage 0 manifest.
```bash
cd ~/ns-allinone-3.45/ns-3.45
cp v4_stage1/smart-home-wifi-v4.cc scratch/
./ns3 build scratch/smart-home-wifi-v4
```
This C++ candidate was derived from the supplied V3 code; ns-3.45 is not installed in our assistant environment, so C++ compilation is **not verified**. If build fails, share the complete error; do not modify the original V3.

## Run one pilot
```bash
python3 v4_stage1/generate_runs_v4.py --phase pilot --limit 1 --dry-run
python3 v4_stage1/generate_runs_v4.py --phase pilot --limit 1
```
The runner discovers the executable under build/scratch or accepts --binary PATH. It runs exactly one process at a time. It stores results under runs/v4_lightweight/pilot with CSV, logs and JSON receipt. A completed run must pass structural checks and retain matching file/source/binary SHA-256 hashes. A failed job stores its partial CSV/log and is not counted; rerun the same ID, not a substitute. If executable/source changes, use a new --out directory for a fresh validated experiment (do not mix revisions).
```bash
ls -lh runs/v4_lightweight/pilot/
cat runs/v4_lightweight/pilot/PILOT-1001.receipt.json
```
Share the receipt, log, and ideally the small pilot CSV. If the first pilot passes, run the remaining five-pilot plan:
```bash
python3 v4_stage1/generate_runs_v4.py --phase pilot
```
The existing verified first pilot is skipped. Pilot run IDs 1001–1005 are separate from train/validation/test and have 900-s duration. A 900-s reference pilot is only a smoke test. A passing result means structural consistency, not successful prediction or sufficient outage counts. Check telemetry distributions, treatment curves, onset counts, association, missingness and wall time. No requirement that interference/obstruction necessarily causes outages: preserve hard negatives. Use only development pilots or training data to decide mechanism parameter revisions; any revisions must be documented and frozen before test. The selected severity ranges (20–100 Mb/s offered excess neighbour traffic, 15–50 dB additional reciprocal link attenuation for 3–6 randomly chosen links) are initial pilot assumptions, not calibration or physical field evidence.

## After pilot approval (do not launch yet)
```bash
python3 v4_stage1/generate_runs_v4.py --phase development --limit 1
```
Development = all 60 train and 24 validation runs. First check other layouts as they appear; run without --limit only after runtime/storage checks. Test phase requires all development/pilot receipts for the same source/binary, and explicit --confirm-model-frozen after model and analysis protocol are frozen; do not run it during tuning. One worker only, no huge parallel workload. The reference windows are 4 hours long; nominal reference test exposure 6.667 link-days, actual exposure subject to censoring.

## Mechanisms
- power_ramp: existing V3 AP-power reduction without forced AP-off; explicitly chosen rather than stochastic mechanism mixing.
- ap_off: abrupt AP disable/restore; context-independent event placement as original.
- interference: extra UDP offered load on original neighbouring co-channel BSS, rising/holding/recovering in 10-s steps; no change to home AP power. Extra traffic is a configured offered load, not measured delivered throughput. The original routine neighbour schedule stays active. The context indicator describes routine scheduled activity only, not injected excess load.
- obstruction: LogDistance plus a MatrixPropagationLossModel chain with zero default extra loss; only selected home AP–station paths receive reciprocal time-varying extra attenuation. No AP/STA TX-power changes. This is an attenuation abstraction of obstruction, not a geometrical ray-tracing model.
- reference: no injected failure, original contextual traffic windows and prespecified time offset. Natural probe outages are possible; report actual counts rather than assume event-free labels.
- Original layout aliases: multifloor and iotheavy are mapped from the manifest's multi-floor and iot-heavy.
- Unused FlowMonitor removed for lightweight operation; original station traces retained.

## Critical timestamp and label conventions
timestamp_s = start of the 1-s bin; bin_end_s = decision availability time. Probe reply counts in V4 are matched to the send bin and counted **only** if received before that bin closes. Late arrivals are separately counted for audit. With station-specific offsets, available reply time varies by station (~0.65–1.0 s); this is an explicit bin-based timeout, not retroactive label assignment. V3 used receive-bin counting; metrics are not exact replicas of V3 under this change. Keep V3 replication separate. Five consecutive bins with probes sent and none answered establish an observed outage at the fifth bin end. first_missed_probe_s records the actual first probe send time of that qualifying streak; confirmation_time_s is the fifth bin end, both emitted only on raw onset rows. Python must derive retrospective merged episodes separately; never use retrospectively merged labels as online gating. Omit bins without a complete 60-s prediction horizon for interval metrics; define exposure consistently. Retain one-to-one event matching, refractory rule and validation-only thresholds. Raw first missed time is used for effective warning analysis; nominal lead is relative to bin-end confirmation, not the bin start.

## Feature hygiene
Legacy rssi_dbm/snr_db/ap_frames_rx are station-side downlink, renamed aliases explicitly exported. Separate AP uplink fields are ap_uplink_rssi_dbm, ap_uplink_sinr_db and ap_uplink_frames_rx. Missing signal values are NaN if no successfully decoded frames. Do not automatically put all columns in a feature matrix! Use explicit whitelists and separate AP-only and station-assisted variants; RSSI/SINR, retry/PHY rate, busy and context observability must be documented. All mechanism metadata, timing, peak, obstruction flags, ramp fractions, labels, future coordinates, seed/run ID, late probe counts, and first_missed/confirmation timestamps are audit-only. The original context variables (occupancy, offered load, interference schedule) are simulated assumptions, not established production router measurements. Distinguish them in limitations and real-world validation.

## Validation completed in assistant environment
Frozen manifest SHA-256, unique IDs and 60/24/36 split, Python syntax, artificial fixture tests of runner audit (valid and deliberately corrupt onset), and output command mapping. **No actual ns-3 compile, pilot trace or simulation outcome is claimed.** The first real compile and pilot are required next. Full data audit, recurrent-event analysis, ablation, paired bootstrap, and physical testbed remain pending.
