import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from mvslib.benchmark import digest
from mvslib.scene import demo_scene
from tools.author_dtu_native import plan, RECIPES
from tools.eth3d_eval import score_rows


class IntegrationRoutes(unittest.TestCase):
    def test_bridge_high_requires_explicit_scenes_and_preserves_recipe(self):
        with TemporaryDirectory() as root:
            base = Path(root)
            repo = base / "repo"
            repo.mkdir()
            (repo / "test_dtu.py").touch()
            data = base / "scenes"
            demo_scene(data / "scan17")
            folder = data / "scan17" / "images"
            raw = Image.new("RGB",(1600,1200))
            for path in folder.glob("*.png"):
                raw.save(path.with_suffix(".jpg"))

            scenes = base / "scene-list.txt"
            scenes.write_text("scan17\n")
            checkpoint = base / "checkpoint"
            checkpoint.write_bytes(b"checkpoint")
            prior = base / "prior"
            prior.write_bytes(b"prior")

            args = argparse.Namespace(model="bridgemvs_high", repo=repo, scene=data,
                                      out=base / "run", scene_list=scenes, checkpoint=checkpoint,
                                      sha256=digest(checkpoint), mono_weights=prior)
            revision = RECIPES[args.model][0]
            with patch("tools.author_dtu_native.subprocess.check_output", side_effect=[revision, ""]):
                report = plan(args)
            self.assertEqual(report["scenes"], ["scan17"])
            self.assertEqual(report["image_size"], [1600, 1152])
            self.assertIn("--use_raw_train", report["command"])
            self.assertIn("--no-metrics", report["command"])
            self.assertEqual(len(report["inputs"]["scan17"]["views"]),5)
            Image.new("RGB",(1152,832)).save(folder / "00000008.jpg")
            with patch("tools.author_dtu_native.subprocess.check_output", side_effect=[revision, ""]):
                with self.assertRaisesRegex(ValueError,"high-resolution"):
                    plan(args)

    def test_eth3d_official_scores_preserve_units_and_threshold_pairing(self):
        fixture = (
            "Tolerances: 0.01 0.02 0.05 0.1 0.2 0.5\n"
            "Completenesses: .25 .4 .7 .8 .9 1\n"
            "Accuracies: .5 .6 .7 .8 .9 1\n"
            "F1-scores: .333333 .48 .7 .8 .9 1\n"
        )
        self.assertEqual(score_rows(fixture)[0],
                         dict(threshold_m=.01, recall=.25, precision=.5, f=.333333))
        with self.assertRaisesRegex(ValueError, "standard ETH3D"):
            score_rows(fixture.replace("0.02", "0.03"))
