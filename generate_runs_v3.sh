#!/usr/bin/env bash
# Generate the v3 trace set for the CA-HMM study (run from the ns-3.45 root).
#
#   bash scratch/generate_runs_v3.sh            # full set
#   N_EVENT=3 N_BASE=1 bash scratch/generate_runs_v3.sh   # quick check
#   N_BASE=0 bash scratch/generate_runs_v3.sh              # events only (v2 baselines stay valid)
#
# Independent runs use a fixed --seed and distinct --run values, as ns-3
# recommends. Event runs use --randomizeEvent=1: each run is an abrupt AP-off
# (probability ABRUPT_P, no precursor) or a gradual power ramp of 15-50 dB that
# leads to an outage only if it breaks the link. FORCED_P>0 restores the v2
# forced AP-off after the ramp. Event-free baselines are identical to v2.
set -euo pipefail

SCENARIOS=${SCENARIOS:-"apartment multifloor iotheavy"}
N_BASE=${N_BASE:-2}          # day-long event-free runs per scenario
N_EVENT=${N_EVENT:-30}       # randomized ramp runs per scenario
EVENT_SECONDS=${EVENT_SECONDS:-1800}
BASE_SECONDS=${BASE_SECONDS:-86400}
FORCED_P=${FORCED_P:-0}
ABRUPT_P=${ABRUPT_P:-0.25}
CONTEXT_RATIO=${CONTEXT_RATIO:-1}   # >1: ramps more likely in busy windows (real context effect)
JOBS=${JOBS:-$(nproc)}
SEED=${SEED:-1}
OUT=${OUT:-$PWD/runs/processed_v2}

# Station counts match the v1 traces (8 per home); raise them here if needed.
declare -A N_STA=([apartment]=8 [multifloor]=8 [iotheavy]=8)
declare -A SCEN_ID=([apartment]=1 [multifloor]=2 [iotheavy]=3)

./ns3 build scratch/smart-home-wifi
BIN=$(ls -t build/scratch/*smart-home-wifi* 2>/dev/null | head -n1)
[[ -x "$BIN" ]] || { echo "smart-home-wifi binary not found under build/scratch" >&2; exit 1; }
mkdir -p "$OUT/baseline" "$OUT/events" "$OUT/logs"

jobs_file=$(mktemp)
for scen in $SCENARIOS; do
  sid=${SCEN_ID[$scen]}; nsta=${N_STA[$scen]}
  # Baselines: run = 1000*scenario + k, random-free schedule, start at midnight.
  for k in $(seq 1 "$N_BASE"); do
    run=$((1000 * sid + k))
    echo "$BIN --scenario=$scen --nStations=$nsta --seed=$SEED --run=$run" \
         "--simSeconds=$BASE_SECONDS --neighbourBss=1" \
         "--outCsv=$OUT/baseline/${scen}_base_run${run}.csv" \
         "> $OUT/logs/${scen}_base_run${run}.log 2>&1" >> "$jobs_file"
  done
  # Event runs: run = 1000*scenario + 100 + k.
  for k in $(seq 1 "$N_EVENT"); do
    run=$((1000 * sid + 100 + k))
    echo "$BIN --scenario=$scen --nStations=$nsta --seed=$SEED --run=$run" \
         "--simSeconds=$EVENT_SECONDS --neighbourBss=1 --injectPowerRamp=1" \
         "--randomizeEvent=1 --forcedOutageProbability=$FORCED_P --abruptProbability=$ABRUPT_P --contextRateRatio=$CONTEXT_RATIO" \
         "--outCsv=$OUT/events/${scen}_event_run${run}.csv" \
         "> $OUT/logs/${scen}_event_run${run}.log 2>&1" >> "$jobs_file"
  done
done

echo "Launching $(wc -l < "$jobs_file") runs with $JOBS parallel jobs; logs in $OUT/logs"
xargs -P "$JOBS" -I{} bash -c '{}' < "$jobs_file"
rm -f "$jobs_file"

# Summary: event type and outage onsets per event run.
python3 - "$OUT/events" <<'PY'
import sys, glob, pandas as pd
rows = []
for f in sorted(glob.glob(f"{sys.argv[1]}/*.csv")):
    d = pd.read_csv(f, usecols=["scenario", "run_id", "event_type", "outage_onset", "time_of_day_s"])
    rows.append(dict(file=f.split("/")[-1], scenario=d.scenario.iloc[0],
                     event_type=d.event_type.iloc[0], onsets=int(d.outage_onset.sum()),
                     start_hour=round(d.time_of_day_s.iloc[0] / 3600, 2)))
s = pd.DataFrame(rows)
print(s.to_string(index=False))
print(s.groupby(["scenario", "event_type"]).agg(runs=("file", "size"),
      runs_with_outage=("onsets", lambda x: int((x > 0).sum())), onsets=("onsets", "sum")))
PY
