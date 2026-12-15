"""Synthetic checks supplied for the user to run; no patient analysis."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import runner
import mmd_core as core


class MDEChecks(unittest.TestCase):
    def test_mmd_against_explicit_pairs(self):
        rng=np.random.default_rng(7)
        x=rng.normal(size=(17,8)); k=np.exp(-core.squared_distances(x)/8)
        np.fill_diagonal(k,0)
        groups=core.memberships(rng,29,17,7)
        expected=[]
        for g in groups:
            a=np.flatnonzero(g); b=np.flatnonzero(1-g)
            expected.append(k[np.ix_(a,a)].sum()/(len(a)*(len(a)-1))
                +k[np.ix_(b,b)].sum()/(len(b)*(len(b)-1))
                -2*k[np.ix_(a,b)].sum()/(len(a)*len(b)))
        np.testing.assert_allclose(core.mmd_statistics(k,groups),expected,atol=1e-14)

    def test_shift_changes_mean_but_not_within_class_sd(self):
        rng=np.random.default_rng(11);x=rng.normal(size=(31,8))
        v=rng.normal(size=8);v/=np.linalg.norm(v)
        g=np.r_[np.ones(13),np.zeros(18)];amount=.65
        y=x+g[:,None]*amount*v
        np.testing.assert_allclose(core.translated_distances(core.squared_distances(x),x@v,g,amount),
            core.squared_distances(y),atol=3e-14)
        self.assertAlmostEqual((x@v)[:13].std(ddof=1),(y@v)[:13].std(ddof=1))

    def test_exact_bound_edges(self):
        self.assertEqual(runner.interval(0,100,.001)[0],0.)
        self.assertEqual(runner.interval(100,100,.001)[1],1.)
        low,high=runner.interval(4200,5000,.0001)
        self.assertLess(low,.84);self.assertGreater(high,.84)
        self.assertGreater(low,.8)

    def test_total_mc_error_budget(self):
        p=runner.PROTOCOL
        spent=sum(p['scenarios']*2*p['mc_error_family']/(p['scenarios']*2*2**r)
                  for r in range(1,p['maximum_confirmation_rounds']+1))
        self.assertLessEqual(spent,p['mc_error_family'])

    def test_atomic_block_resume_does_not_recompute(self):
        with tempfile.TemporaryDirectory() as td:
            job=dict(path=str(Path(td)/'block.npz'),signature='fixture',start=0,end=3,offset=40,
                stop_at=float('inf'),mode='empirical',arm='qc_source',pc=1,shift=.65,patients=149)
            calls=[]
            def fake(job,index):
                calls.append(index);return (.1+index/1000,index,np.zeros((5,8)))
            with patch.object(core,'one_replicate',side_effect=fake):
                runner.block(job);runner.block(job)
            self.assertEqual(calls,[40,41,42])
            with np.load(job['path'],allow_pickle=False) as z:
                self.assertEqual(str(z['signature']),'fixture')
                self.assertEqual(len(z['pvalues']),3)
            with self.assertRaises(ValueError):
                runner.block(dict(job,signature='changed'))

    def test_deadline_does_not_commit_incomplete_block(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'block.npz'
            job=dict(path=str(path),signature='fixture',start=0,end=100,offset=0,stop_at=0)
            self.assertIsNone(runner.block(job))
            self.assertFalse(path.exists())


if __name__=='__main__':
    unittest.main(verbosity=2)
