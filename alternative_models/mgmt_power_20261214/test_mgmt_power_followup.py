"""Checks of the statistic, shift geometry, exact permutation level and restart seeds."""
import ast
import itertools
import os
from pathlib import Path
import subprocess
import unittest

import numpy as np
import mgmt_power_followup as p

ROOT = Path(__file__).resolve().parent


class MathematicalChecks(unittest.TestCase):
    def test_unbiased_statistic_against_explicit_sums(self):
        rng = np.random.default_rng(71)
        x = rng.normal(size=(17, 6))
        x[3] = x[0]
        k = np.exp(-p.squared_distances(x) / 8)
        np.fill_diagonal(k, 0)
        groups = p.memberships(rng, 41, len(x), 7)
        actual = p.mmd_statistics(k, groups)
        reference = []
        for g in groups:
            a, b = np.flatnonzero(g), np.flatnonzero(1-g)
            aa = sum(k[i,j] for i in a for j in a if i != j) / (len(a)*(len(a)-1))
            bb = sum(k[i,j] for i in b for j in b if i != j) / (len(b)*(len(b)-1))
            ab = sum(k[i,j] for i in a for j in b) / (len(a)*len(b))
            reference.append(aa + bb - 2*ab)
        np.testing.assert_allclose(actual, reference, atol=2e-15)

    def test_shift_geometry_and_within_class_sd(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(23, 11))
        axis = rng.normal(size=11); axis /= np.linalg.norm(axis)
        g = np.r_[np.ones(9), np.zeros(14)]
        score = x @ axis
        amount = .65 * score.std(ddof=1)
        shifted = x + amount*g[:,None]*axis
        actual = p.translated_distances(p.squared_distances(x), score, g, amount)
        np.testing.assert_allclose(actual, p.squared_distances(shifted), atol=2e-14)
        after = shifted @ axis
        self.assertAlmostEqual(score[:9].std(ddof=1), after[:9].std(ddof=1), places=13)
        self.assertAlmostEqual(after[:9].mean()-score[:9].mean(), amount, places=13)

    def test_duplicate_compression_preserves_observation_diagonals(self):
        rng = np.random.default_rng(97)
        unique = rng.normal(size=(9,4))
        index = rng.integers(0,9,47)
        small = np.exp(-p.squared_distances(unique)/7)
        large = small[np.ix_(index,index)].copy()
        np.fill_diagonal(large,0)
        groups = p.memberships(rng,97,len(index),19)
        counts = np.stack([np.bincount(index,weights=g,minlength=9) for g in groups])
        actual = p.compressed_mmd_statistics(small,np.bincount(index,minlength=9),counts)
        np.testing.assert_allclose(actual,p.mmd_statistics(large,groups),atol=2e-15)

    def test_exact_permutation_null_level_and_ties(self):
        rng = np.random.default_rng(2026)
        x = rng.normal(size=(8,4))
        k = np.exp(-p.squared_distances(x)/5); np.fill_diagonal(k,0)
        groups=[]
        for selected in itertools.combinations(range(8),3):
            g=np.zeros(8);g[list(selected)]=1;groups.append(g)
        stats=p.mmd_statistics(k,np.array(groups))
        values=np.array([np.mean(stats >= s-1e-12) for s in stats])
        for alpha in (.025,.05,.10):
            self.assertLessEqual(np.mean(values<=alpha),alpha)
        constant=np.ones((8,8));np.fill_diagonal(constant,0)
        np.testing.assert_allclose(p.mmd_statistics(constant,np.array(groups)),0,atol=1e-15)

    def test_same_seed_prefix_after_restart(self):
        job=dict(mode="empirical",arm="qc_source",pc=1,shift=.65,patients=300)
        full=[np.random.default_rng(p.seed_for(job,i)).integers(0,10000000,5).tolist() for i in range(12)]
        resumed=[np.random.default_rng(p.seed_for(job,i)).integers(0,10000000,5).tolist() for i in range(7,12)]
        self.assertEqual(full[7:],resumed)
        changed={**job,"patients":325}
        self.assertFalse(np.array_equal(np.random.default_rng(p.seed_for(job,0)).random(10),np.random.default_rng(p.seed_for(changed,0)).random(10)))

    def test_agrees_with_recovered_original_mmd(self):
        from scipy.spatial.distance import cdist
        source=(ROOT/'original/recovered_inline_scripts.txt').read_text().split("<<'PY'\n")[2].split('\nPY\nBASH')[0]
        node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='mmd')
        scope={'np':np,'cdist':cdist}
        exec(compile(ast.Module(body=[node],type_ignores=[]),'recovered_mmd_reference','exec'),scope)
        rng=np.random.default_rng(35)
        x=rng.normal(size=(29,9));distance=cdist(x,x,metric='sqeuclidean')
        positive=distance[np.triu_indices(len(x),1)];positive=positive[positive>0]
        kernel=np.exp(-distance/np.median(positive));np.fill_diagonal(kernel,0)
        groups=p.memberships(rng,99,29,12)
        np.testing.assert_allclose(scope['mmd'](x,groups),p.mmd_statistics(kernel,groups),atol=2e-15)


class RealInputChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        archive=os.environ.get('MGMT_POWER_ARCHIVE')
        if not archive:
            raise unittest.SkipTest('Set MGMT_POWER_ARCHIVE to run patient-array integration checks')
        p.initialize(archive)

    def test_fold_allocation_retains_original_149_design(self):
        sizes,positives=p.allocations(149)
        self.assertEqual(sizes.tolist(),[31,30,29,29,30])
        self.assertEqual(positives.tolist(),[13,12,13,12,13])
        for n in (200,300,500,1000,4000,5000):
            sizes,positives=p.allocations(n)
            self.assertEqual(int(sizes.sum()),n)
            self.assertTrue((positives>=2).all())

    def test_compressed_real_fold_matches_full_permutation_statistics(self):
        t=p.TEMPLATES["qc_source"][0]
        rng=np.random.default_rng(123)
        donor=rng.choice(t["train"],size=407,replace=True)
        positive=173;g=np.r_[np.ones(positive),np.zeros(len(donor)-positive)]
        for pc_index in (0,1):
            for delta in (0,.65):
                amount=delta*t["sd"][pc_index]
                d=p.translated_distances(t["distance"][np.ix_(donor,donor)],t["scores"][donor,pc_index],g,amount)
                k=np.exp(-d/t["bandwidth"]);np.fill_diagonal(k,0)
                groups=p.memberships(np.random.default_rng(902),p.SETTINGS["permutations"],len(donor),positive)
                actual=p.compressed_statistics(t,donor,pc_index,g,amount,positive,np.random.default_rng(902))
                np.testing.assert_allclose(actual,p.mmd_statistics(k,groups),atol=3e-15)


if __name__=="__main__":
    unittest.main(verbosity=2)
