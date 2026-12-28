"""Fast unit tests. Run from the package directory before notebooks."""
import unittest
from types import SimpleNamespace
import numpy as np
from data import episodes,targets,window
from evaluate import alarms,match,pooled,bootstrap
from config import L,H,WINDOW
class Protocol(unittest.TestCase):
    def test_boundaries(self):
        raw=np.zeros(200,bool);raw[70:75]=True
        elig,y,f=targets(raw,np.array([70]))
        self.assertTrue(y[10] and y[60])
        self.assertFalse(y[9] or y[61] or elig[-H] or elig[70])
        self.assertTrue(np.array_equal(y,f))
    def test_merge_recurrence(self):
        raw=np.zeros(200,bool);raw[70:75]=True;raw[80:85]=True;raw[100:105]=True
        miss=np.arange(200)-4.8
        onset,first=episodes(raw,miss)
        np.testing.assert_array_equal(onset,[70,100])
        self.assertEqual(np.sum(raw),15)
        self.assertAlmostEqual(first[0],65.2)
        elig,y,f=targets(raw,onset)
        self.assertTrue(y[65] and not f[65])
    def test_causal_windows(self):
        x=np.arange(500.).reshape(100,5);y=x.copy();y[51:]+=1000
        np.testing.assert_allclose(window(x)[:51],window(y)[:51],equal_nan=True)
    def test_refractory_matching(self):
        s=np.zeros(200);s[20]=1;s[21]=1;s[80]=1
        x=SimpleNamespace(run="run",key="link",layout="apartment",mechanism="power",elig=np.ones(200,bool),onsets=np.array([40,90]),first_missed=np.array([35.2,85.2]))
        np.testing.assert_array_equal(alarms(s,.5,x.elig),[20,80])
        d=match(x,s,.5);self.assertEqual(d["tp"],2);self.assertEqual(d["fp"],0)
        self.assertAlmostEqual(d["effective"][0],14.2);self.assertEqual(pooled([d])["event_f1"],1.)
        b=bootstrap({"Hybrid":[d],"Other":[d]},n=5)
        self.assertTrue((b.delta_vs_hybrid==0).all())
if __name__=="__main__":unittest.main()
