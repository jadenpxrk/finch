import os
import unittest
from http import HTTPStatus
from unittest.mock import MagicMock, patch


class FinchExtensionParitySubsetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import finch

        try:
            finch.init()
        except RuntimeError:
            pass

    def test_qwen_dense_init_env_key(self) -> None:
        from finch.extension import QwenDenseEmbedding

        with patch.dict(os.environ, {"DASHSCOPE_API_KEY": "env_key"}):
            emb = QwenDenseEmbedding(dimension=128)
            self.assertEqual(emb._api_key, "env_key")

    def test_qwen_dense_init_missing_key(self) -> None:
        from finch.extension import QwenDenseEmbedding

        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                QwenDenseEmbedding(dimension=128)

    @patch("finch.extension.qwen_function.require_module")
    def test_qwen_dense_embed_success(self, mock_require_module) -> None:
        from finch.extension import QwenDenseEmbedding

        mock_dashscope = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status_code = HTTPStatus.OK
        mock_resp.output = {"embeddings": [{"embedding": [0.1, 0.2, 0.3]}]}
        mock_dashscope.TextEmbedding.call.return_value = mock_resp
        mock_require_module.return_value = mock_dashscope

        emb = QwenDenseEmbedding(dimension=3, api_key="test_key")
        emb.embed.cache_clear()
        out = emb.embed("test text")
        self.assertEqual(out, [0.1, 0.2, 0.3])

        mock_dashscope.TextEmbedding.call.assert_called_once_with(
            model="text-embedding-v4",
            input="test text",
            dimension=3,
            output_type="dense",
        )

    @patch("finch.extension.qwen_function.require_module")
    def test_qwen_dense_embed_empty_text(self, _mock_require_module) -> None:
        from finch.extension import QwenDenseEmbedding

        emb = QwenDenseEmbedding(dimension=3, api_key="test_key")
        with self.assertRaises(ValueError):
            emb.embed("")

        with self.assertRaises(TypeError):
            emb.embed(None)  # type: ignore[arg-type]

    def test_qwen_rerank_requires_query_and_field(self) -> None:
        from finch.extension import QwenReRanker

        with self.assertRaises(ValueError):
            QwenReRanker(api_key="test_key")  # type: ignore[call-arg]

        with self.assertRaises(ValueError):
            QwenReRanker(query="q", api_key="test_key")  # type: ignore[call-arg]

    @patch("finch.extension.qwen_function.require_module")
    def test_qwen_rerank_success(self, mock_require_module) -> None:
        from finch import Doc
        from finch.extension import QwenReRanker

        mock_dashscope = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status_code = HTTPStatus.OK
        mock_resp.output = {"results": [{"index": 1, "relevance_score": 0.9}]}
        mock_dashscope.TextReRank.call.return_value = mock_resp
        mock_require_module.return_value = mock_dashscope

        rr = QwenReRanker(query="test", api_key="k", rerank_field="content", topn=1)
        out = rr.rerank(
            {"v": [Doc(id="1", fields={"content": "a"}), Doc(id="2", fields={"content": "b"})]}
        )
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].id, "2")
        self.assertAlmostEqual(float(out[0].score), 0.9, places=6)

    @patch("finch.extension.openai_function.require_module")
    def test_openai_dense_embed_success(self, mock_require_module) -> None:
        from finch.extension import OpenAIDenseEmbedding

        class _EmbItem:
            def __init__(self, embedding):
                self.embedding = embedding

        class _Resp:
            def __init__(self, embedding):
                self.data = [_EmbItem(embedding)]

        class _Embeddings:
            def create(self, **kwargs):
                self.kwargs = kwargs
                return _Resp([0.0, 1.0, 2.0])

        class _Client:
            def __init__(self):
                self.embeddings = _Embeddings()

        class _OpenAI:
            def __init__(self, api_key=None, base_url=None):
                self.api_key = api_key
                self.base_url = base_url

            def __call__(self, *args, **kwargs):  # pragma: no cover
                return _Client()

        # zvec-style: openai.OpenAI() returns a client instance
        openai_mod = MagicMock()
        openai_mod.OpenAI = lambda api_key=None, base_url=None: _Client()
        mock_require_module.return_value = openai_mod

        emb = OpenAIDenseEmbedding(model="text-embedding-3-small", api_key="sk", dimension=3)
        emb.embed.cache_clear()
        out = emb.embed("hello")
        self.assertEqual(out, [0.0, 1.0, 2.0])

    @patch("finch.extension.sentence_transformer_function.require_module")
    def test_default_local_dense_embedding_stubbed(self, mock_require_module) -> None:
        from finch.extension import DefaultLocalDenseEmbedding

        class _ST:
            def __init__(self, *args, **kwargs):
                self.device = kwargs.get("device") or "cpu"

            def get_sentence_embedding_dimension(self):
                return 384

            def encode(self, *args, **kwargs):
                return [0.0] * 384

        st_mod = MagicMock()
        st_mod.SentenceTransformer = _ST
        mock_require_module.return_value = st_mod

        emb = DefaultLocalDenseEmbedding()
        out = emb.embed("hi")
        self.assertEqual(len(out), 384)

    @patch("finch.extension.sentence_transformer_rerank_function.require_module")
    def test_default_local_reranker_stubbed(self, mock_require_module) -> None:
        from finch import Doc
        from finch.extension import DefaultLocalReRanker

        class _CE:
            def __init__(self, *args, **kwargs):
                pass

            def predict(self, pairs, **kwargs):
                # Return higher score for second doc.
                return [0.1, 0.9]

        st_mod = MagicMock()
        st_mod.CrossEncoder = _CE
        mock_require_module.return_value = st_mod

        rr = DefaultLocalReRanker(query="q", rerank_field="content", topn=1)
        out = rr.rerank(
            {
                "v": [
                    Doc(id="1", fields={"content": "a"}),
                    Doc(id="2", fields={"content": "b"}),
                ]
            }
        )
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].id, "2")

    @patch("finch.extension.bm25_embedding_function.require_module")
    def test_bm25_embedding_stubbed(self, mock_require_module) -> None:
        from finch.extension import BM25EmbeddingFunction

        class _Encoder:
            def encode(self, s, mode):
                return {10: 0.5, 2: 1.0}

        class _SVE:
            @staticmethod
            def default(name="zh"):
                return _Encoder()

            def __init__(self, *args, **kwargs):
                self._enc = _Encoder()

            def train(self, corpus):
                return None

        dashtext_mod = MagicMock()
        dashtext_mod.SparseVectorEncoder = _SVE
        mock_require_module.return_value = dashtext_mod

        emb = BM25EmbeddingFunction(language="en")
        out = emb.embed("hello world")
        self.assertEqual(list(out.keys()), [2, 10])


if __name__ == "__main__":
    unittest.main(verbosity=2)
