from __future__ import annotations

import shutil
import tempfile
import unittest

import finch


class FinchReferenceCollectionWorkflowParitySubsetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            finch.init()
        except RuntimeError:
            pass

    def test_complicated_workflow_subset(self) -> None:
        try:
            import numpy as np
        except Exception:  # pragma: no cover
            self.skipTest("numpy is not available")

        root = tempfile.mkdtemp(prefix="finch_parity_workflow_")
        path = f"{root}/collection"
        try:
            schema = finch.CollectionSchema(
                name="test_collection",
                fields=[
                    finch.FieldSchema(
                        "id",
                        finch.DataType.INT64,
                        nullable=False,
                        index_param=finch.InvertIndexParam(enable_range_optimization=True),
                    ),
                    finch.FieldSchema(
                        "name",
                        finch.DataType.STRING,
                        nullable=False,
                        index_param=finch.InvertIndexParam(),
                    ),
                    finch.FieldSchema("weight", finch.DataType.FLOAT, nullable=True),
                ],
                vectors=[
                    finch.VectorSchema(
                        "dense",
                        finch.DataType.VECTOR_FP32,
                        16,
                        index_param=finch.HnswIndexParam(),
                    ),
                    finch.VectorSchema(
                        "sparse",
                        finch.DataType.SPARSE_VECTOR_FP32,
                        0,
                        index_param=finch.HnswIndexParam(),
                    ),
                ],
            )

            opt = finch.CollectionOption(read_only=False, enable_mmap=True)
            col = finch.create_and_open(path=path, schema=schema, option=opt)

            self.assertEqual(col.path, path)
            self.assertEqual(col.schema.name, schema.name)
            self.assertEqual(col.stats.doc_count, 0)

            # Step 2: Create index (should rebuild/replace existing index params).
            col.create_index(field_name="name", index_param=finch.InvertIndexParam(), option=finch.IndexOption())
            _ = col.stats

            # Step 3: Insert doc1
            doc1 = finch.Doc(
                id="1",
                fields={"id": 1, "name": "test1", "weight": 80.5},
                vectors={"dense": np.random.random(16).tolist(), "sparse": {1: 1.0, 2: 2.0}},
            )
            r = col.insert(doc1)
            self.assertTrue(r.ok())
            self.assertEqual(col.stats.doc_count, 1)

            # Step 4: Upsert existing doc1
            doc1u = finch.Doc(
                id="1",
                fields={"id": 1, "name": "test1_updated", "weight": 85.0},
                vectors={"dense": np.random.random(16).tolist(), "sparse": {1: 1.5, 2: 2.5}},
            )
            r = col.upsert(doc1u)
            self.assertTrue(r.ok())
            self.assertEqual(col.stats.doc_count, 1)

            # Step 5: Insert + update doc2
            doc2 = finch.Doc(
                id="2",
                fields={"id": 2, "name": "test2", "weight": 90.0},
                vectors={"dense": np.random.random(16).tolist(), "sparse": {1: 3.0, 2: 4.0}},
            )
            self.assertTrue(col.insert(doc2).ok())
            self.assertEqual(col.stats.doc_count, 2)

            doc2u = finch.Doc(
                id="2",
                fields={"id": 2, "name": "test2_updated", "weight": 95.0},
                vectors={"dense": np.random.random(16).tolist(), "sparse": {1: 3.5, 2: 4.5}},
            )
            self.assertTrue(col.update(doc2u).ok())
            self.assertEqual(col.stats.doc_count, 2)

            # Step 6: Fetch
            fetched = col.fetch(["1", "2"])
            self.assertEqual(len(fetched), 2)
            self.assertEqual(fetched["1"].field("name"), "test1_updated")
            self.assertEqual(fetched["2"].field("name"), "test2_updated")

            # Step 7: Query
            q = col.query(filter="id >= 1", topk=10)
            self.assertEqual(len(q), 2)

            # Step 8: Drop index
            col.drop_index(field_name="name")

            # Step 9: Insert + update doc3
            doc3 = finch.Doc(
                id="3",
                fields={"id": 3, "name": "test3", "weight": 100.0},
                vectors={"dense": np.random.random(16).tolist(), "sparse": {1: 5.0, 2: 6.0}},
            )
            self.assertTrue(col.insert(doc3).ok())
            self.assertEqual(col.stats.doc_count, 3)

            doc3u = finch.Doc(
                id="3",
                fields={"id": 3, "name": "test3_updated", "weight": 105.0},
                vectors={"dense": np.random.random(16).tolist(), "sparse": {1: 5.5, 2: 6.5}},
            )
            self.assertTrue(col.update(doc3u).ok())
            self.assertEqual(col.stats.doc_count, 3)

            # Step 11: Upsert doc4 (new)
            doc4 = finch.Doc(
                id="4",
                fields={"id": 4, "name": "test4", "weight": 110.0},
                vectors={"dense": np.random.random(16).tolist(), "sparse": {1: 7.0, 2: 8.0}},
            )
            self.assertTrue(col.upsert(doc4).ok())
            self.assertEqual(col.stats.doc_count, 4)

            # Step 12: Fetch doc3+doc4
            fetched = col.fetch(["3", "4"])
            self.assertEqual(len(fetched), 2)
            self.assertEqual(fetched["3"].field("name"), "test3_updated")
            self.assertEqual(fetched["4"].field("name"), "test4")

            # Step 13: Query doc3+doc4
            q = col.query(filter="id >= 3", topk=10)
            self.assertEqual(len(q), 2)

            # Step 14: Flush then re-fetch
            col.flush()
            fetched = col.fetch(["1", "2", "3", "4"])
            self.assertEqual(len(fetched), 4)

            # Step 15: Destroy
            col.destroy()
        finally:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)

