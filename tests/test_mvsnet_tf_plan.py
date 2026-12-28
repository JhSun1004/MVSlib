from contextlib import redirect_stdout
import importlib.util
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


class TensorFlowAuthorPlan(unittest.TestCase):
    def test_single_reference_plan_keeps_virtualenv_interpreter(self):
        path=Path(__file__).resolve().parents[1]/"tools/mvsnet_tf.py"
        spec=importlib.util.spec_from_file_location("mvsnet_tf_plan",path)
        tool=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tool)
        with TemporaryDirectory() as temp:
            root=Path(temp)
            interpreter=root/"tf-env/bin/python"
            for d in (interpreter.parent,root/"cams",root/"images"):
                d.mkdir(parents=True)
            interpreter.symlink_to(sys.executable)
            (root/"pair.txt").write_text("2\n11\n1 18 1.0\n18\n1 11 1.0\n")
            for ref in (11,18):
                (root/"images"/f"{ref:08d}.png").write_bytes(b"plan hashes input bytes")
                (root/"cams"/f"{ref:08d}_cam.txt").write_text("plan hashes camera bytes")
            for suffix in (".index",".data-00000-of-00001"):
                (root/("model.ckpt-150000"+suffix)).touch()
            argv=[str(path),"--repo",temp,"--python",str(interpreter),"--scene",temp,
                  "--step","150000","--views","2","--checkpoint-prefix",str(root/"model.ckpt"),
                  "--out",str(root/"output"),"--only-refs","18","--compat-tf2","--plan"]
            buf=StringIO()
            with (patch.object(sys,"argv",argv),redirect_stdout(buf),
                  patch.object(tool.subprocess,"check_output",side_effect=[tool.MVSNET_REVISION,""]),
                  patch.object(tool.subprocess,"run")):
                tool.main()
            plan=json.loads(buf.getvalue())
            self.assertEqual(plan["argv"][0],str(interpreter))
            self.assertEqual(plan["source_ids"],{"18":[11]})
            self.assertEqual(plan["runtime"],"tf2_v1_compat")
            self.assertFalse((root/"output").exists())
