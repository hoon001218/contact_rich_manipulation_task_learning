"""Check the local scene snapshot without starting the simulator."""

import hashlib
import json
from pathlib import Path
import re
import unittest

try:
    from pxr import Usd, UsdUtils
except ImportError:
    Usd = None


ROOT = Path(__file__).resolve().parents[3] / "USD"


class LocalUsdTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))

    def test_snapshot(self):
        files = self.manifest["files"]
        self.assertEqual(len(set(self.manifest["roots"])), 14)
        self.assertTrue(set(self.manifest["roots"]).issubset(files))
        for relative, item in files.items():
            with self.subTest(asset=relative):
                path = ROOT / relative
                self.assertTrue(path.resolve().is_relative_to(ROOT))
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), item["sha256"])

    @unittest.skipIf(Usd is None, "Requires OpenUSD Python bindings")
    def test_all_references_are_local(self):
        # Include inactive variants as well as the layers loaded by the default stage.
        files = self.manifest["files"]
        for relative in files:
            path = ROOT / relative
            if path.suffix in (".usd", ".usda", ".usdc"):
                groups = UsdUtils.ExtractExternalReferences(str(path))
                references = [ref for group in groups for ref in group]
            elif path.suffix == ".mdl":
                references = re.findall(r'texture_2d\("([^"]+)"', path.read_text(encoding="utf-8"))
            else:
                continue
            for ref in references:
                if ref in {"OmniPBR.mdl", "OmniPBR_Opacity.mdl"}:  # Supplied by Kit.
                    continue
                with self.subTest(asset=relative, reference=ref):
                    self.assertFalse(Path(ref).is_absolute() or "://" in ref)
                    resolved = (path.parent / ref).resolve().relative_to(ROOT)
                    self.assertIn(resolved.as_posix(), files)
        for relative in self.manifest["roots"]:
            with self.subTest(stage=relative):
                stage = Usd.Stage.Open(str(ROOT / relative))
                self.assertTrue(stage.GetDefaultPrim())


if __name__ == "__main__":
    unittest.main()
