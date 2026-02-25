from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import finch


class FinchZvecCreateOpenParitySubsetTest(unittest.TestCase):
    def _schema(self) -> finch.CollectionSchema:
        return finch.CollectionSchema(
            name="test_collection",
            vectors=finch.VectorSchema("image", finch.DataType.VECTOR_FP32, 4),
        )

    def test_create_and_open_valid_paths(self):
        with tempfile.TemporaryDirectory() as td:
            path = str(Path(td) / "a" / "b" / "col")
            col = finch.create_and_open(path=path, schema=self._schema(), option=finch.CollectionOption(read_only=False, enable_mmap=True))
            self.assertEqual(col.path, path)
            col.destroy()

    def test_create_and_open_read_only_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path = str(Path(td) / "col")
            with self.assertRaises(ValueError):
                finch.create_and_open(path=path, schema=self._schema(), option=finch.CollectionOption(read_only=True, enable_mmap=True))

    def test_create_and_open_invalid_path(self):
        with self.assertRaises(ValueError):
            finch.create_and_open(path="", schema=self._schema())
        with self.assertRaises(ValueError):
            finch.create_and_open(path=" has_space", schema=self._schema())
        with self.assertRaises(ValueError):
            finch.create_and_open(path="has_space ", schema=self._schema())

    def test_open_invalid_path(self):
        opt = finch.CollectionOption(read_only=False, enable_mmap=True)
        with self.assertRaises(ValueError):
            finch.open("", opt)
        with self.assertRaises(ValueError):
            finch.open("has_space ", opt)

    def test_open_missing_collection_raises(self):
        with tempfile.TemporaryDirectory() as td:
            missing = str(Path(td) / "missing")
            with self.assertRaises(Exception):
                finch.open(missing, finch.CollectionOption(read_only=False, enable_mmap=True))
