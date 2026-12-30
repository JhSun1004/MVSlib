import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from mvslib.benchmark import digest
from mvslib.scene import demo_scene
from tools.author_dtu_native import plan, RECIPES
from tools.colmap_dense import main as colmap_dense
from tools.eth3d_eval import score_rows
from tools.prepare_dtu_common_scene import grid_intrinsics
from tools.prepare_eth3d_cas import camera_to_mm


class IntegrationRoutes(unittest.TestCase):
    def test_eth3d_cas_preserves_depth_endpoints_and_camera_rays(self):
        k = np.array([[1000., 0., 960.], [0., 1000., 640.], [0., 0., 1.]])
        t = np.eye(4)
        t[:3, 3] = [.1, -.25, .5]
        mapped_k, mapped_t, near, step = camera_to_mm(k, t, ["0.5", "4.0"], (.4, .4))
        np.testing.assert_allclose(mapped_k[:2, 2], .4 * (k[:2, 2] + .5) - .5)
        np.testing.assert_array_equal(mapped_t[:3, 3], [100., -250., 500.])
        self.assertEqual(near, 500.)
        self.assertAlmostEqual(near + 191 * 1.06 * step, 4000.)

    def test_dtu_resolution_preserves_anchor_pixel_centres(self):
        raw = np.array([[1200., 15., 800.], [0., 1180., 600.], [0., 0., 1.]])
        anchor = grid_intrinsics(raw, 512)
        expected = raw.copy()
        expected[:2] *= 512 / 1600
        np.testing.assert_array_equal(anchor, expected)
        rays = np.array([[0., .5, -.5], [0., -.2, .3], [1., 1., 1.]])
        for width in (768, 1024):
            with self.subTest(width=width):
                projected = grid_intrinsics(raw, width) @ rays
                np.testing.assert_allclose(projected[:2], (width / 512) * ((anchor @ rays)[:2] + .5) - .5)
                np.testing.assert_array_equal(projected[2], rays[2])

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

    def test_colmap_empty_sparse_model_is_rejected_before_cuda_execution(self):
        with TemporaryDirectory() as root:
            scene = Path(root) / "scene"
            for folder in ("images", "sparse", "stereo"):
                (scene / folder).mkdir(parents=True)
            for path in ("images/00000000.png", "sparse/cameras.txt", "sparse/images.txt",
                         "stereo/patch-match.cfg", "stereo/fusion.cfg"):
                (scene / path).touch()
            (scene / "sparse/points3D.txt").write_text("# Number of points: 0\n")
            args = ["colmap_dense", "--scene", str(scene), "--out", str(Path(root) / "result"),
                    "--execute"]
            with patch("sys.argv", args), patch("tools.colmap_dense.verify_cuda_colmap") as verify:
                with self.assertRaises(SystemExit) as error:
                    colmap_dense()
                verify.assert_not_called()
                self.assertEqual(error.exception.code, 2)
                self.assertFalse((Path(root) / "result").exists())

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
