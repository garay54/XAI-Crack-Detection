from __future__ import annotations

import argparse
import tempfile
import unittest
from pathlib import Path

from xai_crack_detection.common import iter_images, validate_common_arguments
from xai_crack_detection.detect import build_parser


class CliTests(unittest.TestCase):
    def test_parser_exposes_common_arguments(self):
        parser = build_parser()
        destinations = {action.dest for action in parser._actions}
        self.assertTrue({"model", "input", "output", "confidence"} <= destinations)

    def test_iter_images_filters_extensions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "sample.jpg").touch()
            (root / "notes.txt").touch()
            self.assertEqual(iter_images(root), [root / "sample.jpg"])

    def test_missing_model_is_rejected(self):
        parser = argparse.ArgumentParser()
        args = argparse.Namespace(
            model=Path("missing.pt"),
            input=Path("."),
            confidence=0.5,
        )
        with self.assertRaises(SystemExit):
            validate_common_arguments(parser, args)


if __name__ == "__main__":
    unittest.main()

