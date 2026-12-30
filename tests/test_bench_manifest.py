import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from mvslib.bench_manifest import _resources, run_manifest
from mvslib.benchmark import digest
from mvslib.iteration_diagnostics import depth_update_metrics
from mvslib.query_coverage import refusion_delta


class BenchManifest(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.manifest=self.root/"manifest.json"
        for name,xyz in {
            "ref":[[0,0,0],[.001,0,0]],"first":[[0,0,0]],"second":[[.001,0,0]],
        }.items():
            np.save(self.root/f"{name}.npy",np.asarray(xyz))
        def asset(name):
            return dict(path=f"{name}.npy",sha256=digest(self.root/f"{name}.npy"))
        camera=self.root/"cameras.json"
        camera.write_text("{}")
        self.cfg=dict(camera_inputs=dict(path=camera.name,sha256=digest(camera)),dataset="eth3d",role="train",track="common",scene="synthetic_fixture",
                      frame="aligned_fixture",unit="m",baseline="first",evaluator="aligned",
                      evaluation=dict(reference=asset("ref"),thresholds_mm=[.5]),
                      arms={k:dict(frame="aligned_fixture",unit="m",cloud=asset(k),
                                   fusion_protocol="fixture",camera_inputs_sha256=digest(camera)) for k in ("first","second")})

    def score(self):
        self.manifest.write_text(json.dumps(self.cfg))
        return run_manifest(self.manifest)

    def test_metric_unit_and_reference_query_identity(self):
        report=self.score()
        pair=report["runs"]["second"]["metrics"]["thresholds"][0]
        self.assertEqual((pair["new"],pair["lost"]), (1,1))
        self.assertEqual(report["runs"]["second"]["metrics"]["completeness_mm"],.5)

    def test_rejects_mismatched_frame_and_protocol_and_hash(self):
        row=self.cfg["arms"]["second"]
        row["frame"]="wrong"
        with self.assertRaisesRegex(ValueError,"frame/unit"):
            self.score()
        row["frame"]="aligned_fixture"
        row["fusion_protocol"]="different"
        with self.assertRaisesRegex(ValueError,"same fusion"):
            self.score()
        row["fusion_protocol"]="fixture"
        row["camera_inputs_sha256"]="unmatched"
        with self.assertRaisesRegex(ValueError,"camera or view manifest"):
            self.score()
        row["fusion_protocol"]="different"
        self.cfg["track"]="author"
        self.assertEqual(self.score()["track"],"author")
        row["cloud"]["sha256"]="wrong"
        with self.assertRaisesRegex(ValueError,"Asset identity"):
            self.score()

    def test_training_score_cannot_be_labeled_official(self):
        self.cfg["track"]="official-receipt"
        with self.assertRaisesRegex(ValueError,"designated public"):
            self.score()

    def test_ordered_query_saturation_and_pairing(self):
        reference_sha = self.cfg["evaluation"]["reference"]["sha256"]
        for name, data in {"first": [[1,0,0],[1,1,0]], "second": [[1,0,1],[1,0,0]]}.items():
            arm = self.cfg["arms"][name]
            matrix = self.root/f"{name}-support.npy"
            np.save(matrix, np.array(data, dtype=bool))
            receipt = self.root/f"{name}-support.json"
            receipt.write_text(json.dumps(dict(
                cloud_sha256=arm["cloud"]["sha256"], camera_inputs_sha256=arm["camera_inputs_sha256"],
                evaluation_assets=dict(reference=reference_sha), query_population_sha256="a"*64,
                threshold_mm=1., support_mode="projected_ray", reference_ids=[2,7],
                support=dict(path=matrix.name,sha256=digest(matrix)),
            )))
            arm["query_support"] = dict(path=receipt.name,sha256=digest(receipt))
            arm["input_profile"] = dict(raster_wh=[512,384],source_views=4)
        baseline = self.cfg["arms"]["first"]
        path = self.root / baseline["query_support"]["path"]
        item = json.loads(path.read_text())
        full, left_out = self.root/"full.npy", self.root/"left-out.npy"
        np.save(full, np.array([1,1,0],bool))
        np.save(left_out, np.array([1,0,1],bool))
        replay = self.root/"refusion.json"
        replay.write_text(json.dumps(dict(
            mode="refusion", parent_cloud_sha256=baseline["cloud"]["sha256"],
            fusion_protocol="fixture", reference_ids=[2], cloud=self.cfg["arms"]["second"]["cloud"],
            removed_reference_as_source="excluded", source_graph_sha256="b"*64,
        )))
        study = self.root/"study.json"
        study.write_text(json.dumps(dict(
            **{k:item[k] for k in ("cloud_sha256","evaluation_assets","query_population_sha256","threshold_mm")},
            full_coverage=dict(path=full.name,sha256=digest(full)),
            reruns=[dict(removed_reference=7,run_receipt=dict(path=replay.name,sha256=digest(replay)),
                         coverage=dict(path=left_out.name,sha256=digest(left_out)))],
        )))
        item["refusion_study"] = dict(path=study.name,sha256=digest(study))
        path.write_text(json.dumps(item))
        baseline["query_support"]["sha256"] = digest(path)
        scored = self.score()["runs"]
        profile = scored["second"]["query_support"]
        self.assertEqual(profile["paired"], dict(new=1,lost=1,retained=1))
        self.assertEqual(profile["supporting_references_histogram"], [1,1,1])
        self.assertEqual(profile["prefix"][1]["repeated"], 1)
        self.assertEqual(profile["fixed_union_removal"],
                         [dict(reference=2,lost_if_removed=1),dict(reference=7,lost_if_removed=0)])
        self.assertEqual(scored["first"]["refusion_marginals"]["by_removed_reference"][7]["gained_if_removed"], 1)
        self.cfg["arms"]["second"]["input_profile"]["source_views"] = 10
        with self.assertRaisesRegex(ValueError,"input profiles"):
            self.score()

    def test_reference_subset_and_refusion_can_gain_coverage(self):
        scope = dict(expected_reference_ids=[2,7,8], observed_reference_ids=[2,8])
        self.cfg["reference_scope"] = scope
        self.assertEqual(self.score()["reference_scope"]["kind"], "reference_subset_diagnostic")
        scope["observed_reference_ids"] = [8,2]
        with self.assertRaisesRegex(ValueError,"ordered subset"):
            self.score()
        full, leave_one_out = np.array([1,1,0],bool),np.array([1,0,1],bool)
        self.assertEqual(refusion_delta(full,leave_one_out),
                         dict(population=3,lost_if_removed=1,gained_if_removed=1,net_contribution=0))

    def test_recurrent_validity_transitions(self):
        previous = [[5., 20., np.nan, 10.]]
        current = [[np.nan, 10.5, 10., 12.]]
        summary = depth_update_metrics(previous, current, labels=[[5., 10., 10., np.nan]])
        self.assertEqual((summary["became_valid"],summary["became_missing"]),(1,1))
        self.assertEqual(summary["accuracy_transition"],
                         dict(tolerance_mm=1., label_population=3, previously_correct=1, currently_correct=2,
                              corrected=2, original_correct_lost=1))

    def test_optional_yaml_and_resource_counts(self):
        try:
            import yaml
        except ModuleNotFoundError:
            self.skipTest("PyYAML optional extra")
        path = self.root / "manifest.yaml"
        path.write_text(yaml.safe_dump(self.cfg))
        self.assertEqual(run_manifest(path)["runs"]["first"]["metrics"]["completeness_mm"], .5)
        resource = {"cloud_sha256": "fixture", "inference_s": 4, "reference_count": 8}
        self.assertEqual(_resources(resource, "fixture")["mean_reference_inference_s"], .5)
        info = dict(iterations_per_stage=[8,8],passes_per_reference=2)
        self.assertEqual(_resources({**resource,"recurrent":info}, "fixture")["recurrent"]["updates_per_reference"],32)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            _resources({**resource, "reference_count": 0}, "fixture")
