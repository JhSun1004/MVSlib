import unittest

import numpy as np

from mvslib.neural.dtu import DTUComparison,DTUReference,score_dtu_points


class DTUProtocol(unittest.TestCase):
    def test_observation_and_laser_planes_preserve_both_denominators(self):
        laser=np.array([[0,0,1],[1,0,1],[0,0,0]],dtype=float)
        mask=np.zeros((3,3,3),dtype=bool)
        mask[:2,0,1]=True
        reference=DTUReference(
            laser,mask,np.array([[0,0,0],[2,2,2]],dtype=float),np.array([1.]),
            np.array([0,0,1,-.5]),{"laser":"fixture"},
        )
        report=score_dtu_points(
            np.array([[1,0,1],[0,1,1]]),reference,baseline=np.array([[0,0,1]]),
            radius_mm=0,patch_mm=0,thresholds_mm=(.5,1.),
        )
        self.assertEqual(report["accuracy_population"],1)
        self.assertEqual(report["completeness_population"],2)
        self.assertEqual(report["overall_mm"],.25)
        self.assertEqual(report["thresholds"][0]["new"],1)
        self.assertEqual(report["thresholds"][0]["lost"],1)
        self.assertEqual(report["thresholds"][1]["f"],1.)

    def test_trimmed_means_keep_threshold_denominators(self):
        laser=np.array([[0,0,1],[2,0,1]],dtype=float)
        reference=DTUReference(
            laser,np.ones((3,3,3),dtype=bool),np.array([[0,0,0],[2.5,2.5,2.5]]),
            np.array([1.]),np.array([0,0,1,0]),{},
        )
        r=score_dtu_points(laser[:1],reference,radius_mm=0,max_mm=1.0,thresholds_mm=(1.0,))
        self.assertEqual(r["completeness_population"],2)
        self.assertEqual(r["completeness_trimmed_population"],1)
        self.assertEqual(r["overall_mm"],0)
        self.assertEqual(r["thresholds"][0]["recall"],.5)


    def test_cached_baseline_matches_individual_scoring(self):
        laser=np.array([[0,0,1],[1,0,1],[2,0,1]],dtype=float)
        reference=DTUReference(
            laser,np.ones((3,3,3),dtype=bool),np.array([[0,0,0],[2.5,2.5,2.5]],dtype=float),
            np.array([1.]),np.array([0,0,1,0]),{},
        )
        baseline=laser[:2]
        comparison=DTUComparison(baseline,reference)
        for cloud in (baseline,laser[1:]):
            cached=comparison.score(cloud).copy()
            direct=score_dtu_points(cloud,reference,baseline=baseline)
            cached.pop("seconds")
            direct.pop("seconds")
            self.assertEqual(cached,direct)
