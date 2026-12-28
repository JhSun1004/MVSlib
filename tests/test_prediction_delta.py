import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from mvslib.prediction_delta import compare


class PredictionDelta(unittest.TestCase):
    def test_depth_tail_and_directional_confidence_gate(self):
        with TemporaryDirectory() as tmp:
            a,b=(Path(tmp)/name for name in ("a","b"))
            for root,depth,conf in ((a,[10,20,0],[.6,.4,0]),(b,[12,32,15],[.4,.6,.7])):
                root.mkdir()
                for file in ("inputs.json","config.json"):
                    (root/file).write_text(json.dumps({"fixture":True}))
                np.savez(root/"00000007.npz",z_mm=np.array([depth]),confidence=np.array([conf]))
            report=compare(a,b,confidence_limits=(.5,),depth_limits=(10,))
            self.assertEqual(report["depth_mm"]["pixels"],2)
            self.assertEqual(report["depth_mm"]["max"],12)
            self.assertEqual(report["references"][0]["worst_yx"],[0,1])
            self.assertEqual(report["references"][0]["only_right"],1)
            self.assertEqual(report["confidence_gates"][.5],
                             dict(enabled=2,disabled=1,tail_enabled=1,tail_disabled=0))
            self.assertEqual(report["depth_exceedances"][10],1)
            (b/"inputs.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"manifests differ"):
                compare(a,b)
