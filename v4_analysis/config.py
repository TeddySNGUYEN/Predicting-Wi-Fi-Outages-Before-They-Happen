"""Prespecified candidate V4 protocol. Review before full development; never change after unlock."""
from pathlib import Path
import os
ROOT=Path(__file__).resolve().parent
DATA=Path(os.environ.get("V4_DATA",ROOT.parent/"runs/v4_lightweight")).resolve()
SMOKE=os.environ.get("V4_SMOKE")=="1"
OUT=ROOT/("smoke_outputs" if SMOKE else "outputs")
OUT.mkdir(exist_ok=True)
SEED=42
L,H,WINDOW,MERGE=10,60,10,10
FA_BUDGET=10.
N_BOOT=1000
NEG_CAP=100_000
RF_TREES=100
OBS=["loss_logit","rtt_log","jitter_log","rssi_dbm","sinr_db","ap_frames_log","retry_logit","phy_rate_mbps","downshifts_log","busy_logit"]
CTX=["hour_sin","hour_cos","occupancy","active_stations","offered_load_mbps","scheduled_task","interference_context"]
# 3 additional AP-side signals; no station-side signal gets relabeled as AP-side.
AP_OBS=["ap_uplink_rssi_dbm","ap_uplink_sinr_db","ap_uplink_frames_log"]
