import contextlib
import io
import json
from pathlib import Path
import unittest

from mvslib.algorithms import directory, execution_paths
from mvslib.cli import main


class AlgorithmPlatform(unittest.TestCase):
    def test_directory_binds_existing_adapters_and_twenty_targets(self):
        data = directory()
        root = Path(__file__).resolve().parents[1]
        paths = execution_paths(data)
        self.assertEqual(len(data["benchmark_targets"]),20)
        self.assertEqual(len(paths),sum(len(m["paths"]) for m in data["methods"]))
        for _, row in paths.values():
            for key in ("entry","config","fixture","verification"):
                if key in row:
                    self.assertTrue((root/row[key]).is_file(),row[key])

    def test_list_and_no_training_for_external_path(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            main(["list-models"])
        records = {r["name"]:r for r in json.loads(stdout.getvalue())}
        self.assertEqual(records["GoMVS"]["paths"][0]["commands"],["predict","reconstruct"])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["train","--model","geomvsnet"])
