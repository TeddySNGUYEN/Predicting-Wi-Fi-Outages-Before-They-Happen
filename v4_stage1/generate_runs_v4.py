#!/usr/bin/env python3
"""Sequential, manifest-driven ns-3.45 runner. No third-party Python packages."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
from collections import Counter, deque

ROOT = Path(__file__).resolve().parent
LAYOUT = {'apartment':'apartment','multi-floor':'multifloor','iot-heavy':'iotheavy'}
EVENT_TYPE = {'power_ramp':'ramp','interference':'interference','obstruction':'obstruction',
              'ap_off':'ap_off','reference':'none'}
REQUIRED = set('run_id seed scenario station_id timestamp_s bin_end_s probe_tx probe_rx '
               'probe_sent_time_s late_probe_rx outage_label outage_observed outage_onset '
               'first_missed_probe_s confirmation_time_s event_type mechanism '
               'rssi_dbm snr_db downlink_rssi_dbm downlink_sinr_db ap_uplink_rssi_dbm '
               'ap_uplink_sinr_db ap_uplink_frames_rx ap_frames_rx busy_ratio '
               'obstruction_selected obstruction_extra_loss_db interference_extra_mbps '
               'power_ramp_fraction degradation_fraction'.split())

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def load(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))

def check_manifest(rows, pilots):
    assert len(rows)==120 and Counter(r['split'] for r in rows)=={'train':60,'validation':24,'test':36}
    assert len(pilots)==5 and all(r['split']=='pilot' for r in pilots)
    assert len({(r['rng_seed'],r['rng_run']) for r in rows+pilots})==125
    assert len({r['run_id'] for r in rows+pilots})==125

def command(binary, r, target):
    args=[str(binary),f"--scenario={LAYOUT[r['layout']]}",f"--mechanism={r['mechanism']}",
          f"--nStations={r['stations']}",f"--seed={r['rng_seed']}",f"--run={r['rng_run']}",
          f"--simSeconds={r['duration_s']}",f"--probeInterval={r['bin_seconds']}",
          f"--outCsv={target}", "--neighbourBss=1"]
    if r['role']=='reference':
        args.append(f"--timeOffset={int(r['reference_start_hour'])*3600}")
    else:args.append(f"--contextRateRatio={r['context_ratio']}")
    return args

def audit(path,r):
    """Streaming structural, physical-direction schema and causal label checks."""
    duration=int(r['duration_s']); nsta=int(r['stations'])
    count=0; onsets=0; tx_count=0; rx_count=0; late=0; ul=0; dl=0
    previous=False; last=deque(maxlen=5)
    max_extra=0.0; max_loss=0.0; max_ramp=0.0; max_degradation=0.0
    selected=set()
    with path.open(newline='') as f:
        rd=csv.DictReader(f)
        missing=REQUIRED-set(rd.fieldnames or [])
        if missing:raise ValueError(f"Missing columns: {sorted(missing)}")
        for x in rd:
            sta,t=divmod(count,duration)
            if int(x['station_id'])!=sta or float(x['timestamp_s'])!=t or float(x['bin_end_s'])!=t+1:
                raise ValueError(f"Wrong station / timestamp at row {count}")
            if t==0:last.clear();previous=False
            if int(x['run_id'])!=int(r['rng_run']) or int(x['seed'])!=int(r['rng_seed']):
                raise ValueError("Seed/run identity mismatch")
            if x['scenario']!=LAYOUT[r['layout']] or x['mechanism']!=r['mechanism'] or x['event_type']!=EVENT_TYPE[r['mechanism']]:
                raise ValueError("Scenario or mechanism mismatch")
            tx,rx=int(x['probe_tx']),int(x['probe_rx'])
            if not (0<=rx<=tx<=1 and 0<=float(x['busy_ratio'])<=1):
                raise ValueError("Invalid probe or busy counts")
            sent=float(x['probe_sent_time_s'])
            if tx and not (t<=sent<t+1):raise ValueError("Probe timestamp outside bin")
            last.append((tx==1 and rx==0,sent))
            expected=len(last)==5 and all(failed for failed,_ in last)
            if int(x['outage_observed'])!=expected or int(x['outage_label'])!=expected:
                raise ValueError("Causal outage label mismatch")
            onset=expected and not previous
            if int(x['outage_onset'])!=onset:raise ValueError("Onset mismatch")
            if onset:
                if abs(float(x['first_missed_probe_s'])-last[0][1])>1e-5 or float(x['confirmation_time_s'])!=t+1:
                    raise ValueError("Effective onset / confirmation mismatch")
            previous=expected; onsets+=onset; tx_count+=tx; rx_count+=rx;late+=int(x['late_probe_rx'])
            for count_key,signal_keys in [('ap_frames_rx',('downlink_rssi_dbm','downlink_sinr_db')),
                                          ('ap_uplink_frames_rx',('ap_uplink_rssi_dbm','ap_uplink_sinr_db'))]:
                n=int(x[count_key])
                if n<0 or any(math.isfinite(float(x[k]))!=(n>0) for k in signal_keys):
                    raise ValueError("Decoded-frame count and signal missingness mismatch")
                if count_key=='ap_frames_rx':dl+=n
                else:ul+=n
            if int(x['obstruction_selected']):selected.add(sta)
            max_extra=max(max_extra,float(x['interference_extra_mbps']))
            max_loss=max(max_loss,float(x['obstruction_extra_loss_db']))
            max_ramp=max(max_ramp,float(x['power_ramp_fraction']))
            max_degradation=max(max_degradation,float(x['degradation_fraction']))
            count+=1
    if count!=duration*nsta:raise ValueError(f"Expected {duration*nsta} rows; got {count}")
    if tx_count==0 or dl==0 or ul==0:raise ValueError("No probe or decoded directional telemetry")
    if (max_extra>0)!=(r['mechanism']=='interference') or (max_loss>0)!=(r['mechanism']=='obstruction') or (max_ramp>0)!=(r['mechanism']=='power_ramp'):
        raise ValueError("Treatment audit mismatch")
    if r['mechanism']=='obstruction' and not 3<=len(selected)<=6:raise ValueError("Obstruction selection mismatch")
    if r['mechanism']!='obstruction' and selected:raise ValueError("Unexpected obstruction")
    return dict(rows=count,onsets=onsets,probe_tx=tx_count,probe_rx=rx_count,late_rx=late,
                ap_uplink_frames=ul,station_downlink_frames=dl,max_extra_mbps=max_extra,
                max_obstruction_db=max_loss,max_power_ramp_fraction=max_ramp,
                max_degradation_fraction=max_degradation,obstructed_stations=sorted(selected))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ns3-root',type=Path,default=Path.cwd())
    p.add_argument('--phase',choices=['pilot','development','test'],default='pilot')
    p.add_argument('--binary',type=Path,help='Explicit compiled executable if auto detection ambiguous')
    p.add_argument('--out',type=Path,default=Path('runs/v4_lightweight'))
    p.add_argument('--limit',type=int,default=None,help='Maximum number of new runs, e.g. 1')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--confirm-model-frozen',action='store_true')
    a=p.parse_args()
    if a.limit is not None and a.limit<1:p.error('--limit must be >=1')
    root=a.ns3_root.resolve(); out=(root/a.out).resolve()
    source=root/'scratch/smart-home-wifi-v4.cc'
    if not source.is_file():p.error(f'Copy smart-home-wifi-v4.cc into {root}/scratch first')
    if sha(ROOT/'run_manifest.csv')!=(ROOT/'manifest.sha256').read_text().split()[0]:p.error('Manifest checksum mismatch')
    rows=load(ROOT/'run_manifest.csv'); pilots=load(ROOT/'pilot_manifest.csv');check_manifest(rows,pilots)
    if a.binary:
        binary=(root/a.binary).resolve()
    else:
        matches=sorted(f for f in (root/'build/scratch').glob('*smart-home-wifi-v4*') if f.is_file() and os.access(f,os.X_OK))
        if len(matches)!=1:
            p.error(f'Expected one executable in build/scratch; got {matches}. Build first or use --binary.')
        binary=matches[0].resolve()
    if not binary.is_file() or not os.access(binary,os.X_OK):p.error(f'Not executable: {binary}')
    code_hash=sha(source); binary_hash=sha(binary)
    def files(r):
        d=out/r['split']; return d/(r['run_id']+'.csv'),d/(r['run_id']+'.receipt.json')
    def valid_receipt(r):
        f,m=files(r)
        if not f.is_file() or not m.is_file():return False
        try:
            v=json.loads(m.read_text())
            return v['manifest_row']==r and v['source_sha256']==code_hash and v['binary_sha256']==binary_hash and v['csv_sha256']==sha(f)
        except (OSError,ValueError,KeyError):return False
    if a.phase!='pilot' and not a.dry_run and not all(valid_receipt(r) for r in pilots):
        p.error('All five pilots must pass with this exact source and executable before development/test.')
    if a.phase=='test':
        if not a.confirm_model_frozen:p.error('Test requires explicit --confirm-model-frozen after model/protocol choices.')
        if not a.dry_run and not all(valid_receipt(r) for r in rows if r['split']!='test'):
            p.error('Complete all development runs before test.')
    selected=pilots if a.phase=='pilot' else [r for r in rows if (r['split']=='test')==(a.phase=='test')]
    todo=0
    for r in selected:
        f,m=files(r)
        if valid_receipt(r):
            print('SKIP verified',r['run_id'],flush=True);continue
        if f.exists() or m.exists():
            p.error(f'Stale/unverified completed file {f}; inspect and move aside or choose a fresh --out directory.')
        tmp=f.with_suffix('.csv.partial'); log=f.with_suffix('.log')
        argv=command(binary,r,tmp)
        print('RUN',r['run_id'],r['mechanism'],r['split'],flush=True)
        if a.dry_run:print(json.dumps(argv));todo+=1
        else:
            f.parent.mkdir(parents=True,exist_ok=True)
            if tmp.exists():tmp.replace(tmp.with_name(tmp.name+f'.previous-{time.time_ns()}'))
            start=time.monotonic()
            with log.open('w') as handle:
                subprocess.run(argv,cwd=root,stdout=handle,stderr=subprocess.STDOUT,check=True)
            summary=audit(tmp,r)
            receipt=dict(manifest_row=r,source_sha256=code_hash,binary_sha256=binary_hash,
                         csv_sha256=sha(tmp),wall_s=round(time.monotonic()-start,2),audit=summary)
            tmp.replace(f)
            temp_receipt=m.with_suffix('.tmp');temp_receipt.write_text(json.dumps(receipt,indent=2))
            temp_receipt.replace(m)
            print('PASS',r['run_id'],receipt['wall_s'],'wall seconds',json.dumps(summary),flush=True)
            todo+=1
        if a.limit is not None and todo>=a.limit:break
    print('New runs:',todo,'(planned only)' if a.dry_run else '')
if __name__=='__main__':main()
