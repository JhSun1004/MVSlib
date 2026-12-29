import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from mvslib.benchmark import digest, read_cloud
from mvslib.geometry_inputs import deployment_normal_hashes, inspect_sparse_geometry, scene_identity
from mvslib.scene import demo_scene


class GeometryInputs(unittest.TestCase):
    def test_sparse_prior_and_normals_are_bound_to_exact_camera_inputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene = root / "scene"
            demo_scene(scene)
            identity = scene_identity(scene)
            prior = root / "sparse.npy"
            np.save(prior, [[0., 0., 500.], [0., 0., -10.]])
            manifest = root / "sparse.json"
            doc = dict(schema=1, role="inference_prior", frame="scene_world", unit="mm",
                       camera_inputs=identity, cloud=dict(path=prior.name,sha256=digest(prior)))
            manifest.write_text(json.dumps(doc))
            result = inspect_sparse_geometry(scene,manifest,unit="mm")
            self.assertEqual(result["per_view"]["11"], dict(visible_points=1,z_range=[500.,500.]))

            normal = root / "00000011.npy"
            np.save(normal,np.ones((3,60,88),dtype=np.float32))
            normals = root / "normals.json"
            doc = dict(schema=1,role="deployment_prediction", encoding="camera_xyz_chw_01",
                       producer="fixture",weights_sha256="0"*64,camera_inputs=identity,
                       normals={"11":digest(normal)})
            normals.write_text(json.dumps(doc))
            self.assertEqual(deployment_normal_hashes(scene,root,normals,[11]),doc["normals"])
            (scene/"pair.txt").write_text((scene/"pair.txt").read_text()+"\n")
            with self.assertRaisesRegex(ValueError,"identity differs"):
                deployment_normal_hashes(scene,root,normals,[11])
            with self.assertRaisesRegex(ValueError,"camera binding"):
                inspect_sparse_geometry(scene,manifest,unit="mm")

    def test_standard_big_endian_ply_keeps_points_and_rgb(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cloud.ply"
            header = ("ply\nformat binary_big_endian 1.0\nelement vertex 1\n"
                      "property float32 x\nproperty float32 y\nproperty float32 z\n"
                      "property uint8 red\nproperty uint8 green\nproperty uint8 blue\nend_header\n")
            row = np.array([(1.,2.,3.,255,128,0)],dtype=[(k,">f4") for k in "xyz"]+
                           [(k,"u1") for k in ("red","green","blue")])
            path.write_bytes(header.encode()+row.tobytes())
            points, colors = read_cloud(path,colors=True)
            np.testing.assert_array_equal(points,[[1,2,3]])
            np.testing.assert_array_equal(colors,[[255,128,0]])
