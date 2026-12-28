"""Small artificial fixtures test runner logic only; not Wi-Fi simulations."""
import csv
import tempfile
import unittest
from pathlib import Path
from generate_runs_v4 import audit, load, check_manifest, ROOT, REQUIRED, command, sha

class RunnerTests(unittest.TestCase):
    def test_manifest(self):
        m=load(ROOT/'run_manifest.csv');p=load(ROOT/'pilot_manifest.csv')
        check_manifest(m,p)
        self.assertEqual(sha(ROOT/'run_manifest.csv'),(ROOT/'manifest.sha256').read_text().split()[0])
        args=command(Path('/fake/ns3'), p[-1], Path('/fake/out.csv'))
        self.assertIn('--timeOffset=64800',args)
        self.assertIn('--mechanism=reference',args)
    def fixture(self,path,wrong=False):
        r=dict(run_id='FIXTURE',rng_seed='1',rng_run='1',stations='1',duration_s='8',
               layout='apartment',mechanism='reference')
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=sorted(REQUIRED));w.writeheader()
            for t in range(8):
                x={k:'0' for k in REQUIRED}
                failed=1<=t<=5
                x.update(run_id='1',seed='1',scenario='apartment',station_id='0',
                         timestamp_s=t,bin_end_s=t+1,probe_tx=1,probe_rx=0 if failed else 1,
                         probe_sent_time_s=t+0.05,outage_observed=int(t==5),
                         outage_label=int(t==5),outage_onset=int(t==5 and not wrong),
                         first_missed_probe_s=1.05 if t==5 else 'nan',
                         confirmation_time_s=6 if t==5 else 'nan',event_type='none',
                         mechanism='reference',rssi_dbm=-60,snr_db=30,downlink_rssi_dbm=-60,
                         downlink_sinr_db=30,ap_uplink_rssi_dbm=-62,ap_uplink_sinr_db=28,
                         ap_uplink_frames_rx=1,ap_frames_rx=1)
                w.writerow(x)
        return r
    def test_valid_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'fixture.csv'; r=self.fixture(f)
            self.assertEqual(audit(f,r)['onsets'],1)
    def test_wrong_label_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'fixture.csv';r=self.fixture(f,wrong=True)
            with self.assertRaisesRegex(ValueError,'Onset mismatch'):audit(f,r)

if __name__=='__main__':unittest.main()
