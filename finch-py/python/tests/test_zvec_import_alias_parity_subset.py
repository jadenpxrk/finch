from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import importlib


class FinchZvecImportAliasParitySubsetTest(unittest.TestCase):
    def test_import_zvec_uses_finch_implementation(self) -> None:
        import finch
        import zvec

        self.assertIs(zvec.Collection, finch.Collection)
        self.assertIs(zvec.Doc, finch.Doc)
        self.assertIsNotNone(zvec.CollectionSchema)
        self.assertTrue(callable(zvec.create_and_open))

        # Leaf-module aliases should not create duplicate class objects.
        z_mod = importlib.import_module("zvec.extension.embedding_function")
        f_mod = importlib.import_module("finch.extension.embedding_function")
        self.assertIs(z_mod, f_mod)
        self.assertIs(z_mod.DenseEmbeddingFunction, f_mod.DenseEmbeddingFunction)

        # `_zvec` is a Finch-provided shim that re-exports Finch's native types,
        # so upstream-style imports like `from _zvec.param import _VectorQuery` work.
        z_native = importlib.import_module("_zvec")
        z_param = importlib.import_module("_zvec.param")
        self.assertIs(z_native._Doc, finch._finch._Doc)
        self.assertIs(z_param._VectorQuery, finch._finch._VectorQuery)

        with tempfile.TemporaryDirectory(prefix="finch_zvec_alias_") as tmp:
            path = str(Path(tmp) / "alias_test_collection")
            schema = zvec.CollectionSchema(
                name="alias_test",
                vectors=zvec.VectorSchema("v", zvec.DataType.VECTOR_FP32, 4),
            )
            col = zvec.create_and_open(path=path, schema=schema)
            try:
                col.insert(
                    [
                        zvec.Doc(id="a", vectors={"v": [0.1, 0.2, 0.3, 0.4]}),
                        zvec.Doc(id="b", vectors={"v": [0.2, 0.3, 0.4, 0.1]}),
                    ]
                )
                out = col.query(zvec.VectorQuery("v", vector=[0.1, 0.2, 0.3, 0.4]), topk=2)
                self.assertEqual(len(out), 2)
                self.assertEqual(out[0].id, "a")
            finally:
                col.destroy()


if __name__ == "__main__":
    unittest.main(verbosity=2)
