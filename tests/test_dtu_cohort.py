import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mvslib.benchmark import digest
from tools.aggregate_dtu_cohort import aggregate


class CohortTest(unittest.TestCase):
    def test_macro_uses_all_registered_scenes_and_rejects_recipe_drift(self):
        policy=dict(radius_mm=.2,patch_mm=60.,strict_mean_cutoff_mm=20.,seed=2020)
        recipe=dict(sources=4,votes=2)
        with TemporaryDirectory() as d:
            root=Path(d)
            spec=dict(methods=["cas"],baseline="cas",fusion_protocol="common",
                      evaluation_policy=policy,common_recipe=recipe,scenes=[])
            for name,value in (("scan1",1.),("scan2",3.)):
                metrics=dict(unit="mm",protocol="dtu_pointcloud_seeded_python_v1",**policy,
                             reference_sha256={"laser":name},completeness_population=10,
                             accuracy_mm=value,completeness_mm=value,overall_mm=value,
                             thresholds=[dict(threshold_mm=t,f=.5,new=0,lost=0,net=0)
                                         for t in (.5,1.,2.,4.)])
                payload=dict(scene=name,role="train",dataset="dtu",unit="mm",track="common",
                             evaluator="dtu-seeded",camera_inputs_sha256=name,
                             baseline="cas",evaluation_assets={"laser":name},
                             runs=dict(cas=dict(fusion_protocol="common",metrics=metrics,cloud_sha256=name)))
                receipt=root/(name+".json")
                receipt.write_text(json.dumps(payload))
                spec["scenes"].append(dict(scene=name,role="train",verified_recipe=recipe,
                                           receipt=dict(path=receipt.name,sha256=digest(receipt))))
            manifest=root/"spec.json"
            manifest.write_text(json.dumps(spec))
            summary=aggregate(manifest)
            self.assertEqual(summary["macro"]["cas"]["registered_scene_mean"]["overall_mm"],2.0)
            self.assertIsNone(summary["macro"]["cas"]["registered_scene_mean"]["depth_mae_mm"])
            raw = receipt.read_text()
            payload["reference_scope"] = dict(kind="reference_subset_diagnostic",
                                                expected_reference_ids=[0,1],observed_reference_ids=[0])
            receipt.write_text(json.dumps(payload))
            spec["scenes"][1]["receipt"]["sha256"] = digest(receipt)
            manifest.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError,"Reference subset"):
                aggregate(manifest)
            receipt.write_text(raw)
            spec["scenes"][1]["receipt"]["sha256"] = digest(receipt)
            spec["scenes"][1]["verified_recipe"]={"sources":3}
            manifest.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError,"recipe"):
                aggregate(manifest)
            del spec["scenes"][1]["receipt"]
            manifest.write_text(json.dumps(spec))
            summary=aggregate(manifest)
            self.assertEqual(summary["scored_cells"],1)
            self.assertIsNone(summary["macro"]["cas"]["registered_scene_mean"]["overall_mm"])
