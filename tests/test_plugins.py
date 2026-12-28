"""Private plugin locks are checked against synthetic local files before import."""

import importlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mvslib.benchmark import digest
from mvslib.neural.plugins import load_plugins


class PluginLock(unittest.TestCase):
    def test_requires_locked_transitive_files_before_registering(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            package=root/"mvslib_fixture_private"
            package.mkdir()
            init=package/"__init__.py"
            init.write_text("")
            registration=package/"entry.py"
            registration.write_text("from .helper import OFFSET\n")
            helper=package/"helper.py"
            helper.write_text("OFFSET=1\n")
            lock=root/"lock.json"
            module="mvslib_fixture_private.entry"
            files={p.relative_to(root).as_posix():digest(p) for p in (init,registration,helper)}
            lock.write_text(json.dumps(dict(schema=1,modules={module:dict(root=".",files=files)})))
            importlib.invalidate_caches()
            with patch.object(sys,"path",[tmp,*sys.path]):
                helper.write_text("OFFSET=2\n")
                with self.assertRaisesRegex(ValueError,"source differs"):
                    load_plugins([module],lock=lock)
                self.assertNotIn("mvslib_fixture_private",sys.modules)
                helper.write_text("OFFSET=1\n")
                identity=load_plugins([module],lock=lock)
                self.assertEqual(identity[module]["files"],3)
                self.assertNotIn(tmp,json.dumps(identity))
                self.assertEqual(load_plugins([module],lock=lock),identity)
                for key in (module,"mvslib_fixture_private.helper","mvslib_fixture_private"):
                    sys.modules.pop(key,None)
