# FILE MAP — data_pipeline/vector_indexer.py
#
# Vai trò: index article/clause vào Qdrant khi `VECTOR_INDEXING_ENABLED=True`.
# Khi disabled, constructor không tạo client/model và `upsert_document()` trả 0,
# vì vậy ingestion vẫn thành công mà không có vector index.
#
# Payload point gồm doc_id/article_id/clause_id, level, law_type, title, text và
# metadata penalty/scope/fine. ID point dùng uuid5 ổn định từ article/clause ID;
# encode bằng `embedding_model_name`, normalize embedding và upsert vào collection.
# Qdrant lỗi sẽ propagate lên pipeline và làm document failed.

from uuid import NAMESPACE_URL, uuid5

from data_pipeline.config import Settings, get_settings
from data_pipeline.models import ParsedDocument


class QdrantVectorIndexer:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.enabled = self.settings.vector_indexing_enabled
        self.client = None
        self.model = None
        self.models_module = None

        if not self.enabled:
            return

        from qdrant_client import QdrantClient
        from qdrant_client import models as qdrant_models
        from sentence_transformers import SentenceTransformer

        self.client = QdrantClient(url=self.settings.qdrant_url)
        self.model = SentenceTransformer(self.settings.embedding_model_name)
        self.models_module = qdrant_models
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        assert self.client is not None
        assert self.model is not None
        assert self.models_module is not None

        vector_size = self.model.get_sentence_embedding_dimension()
        try:
            self.client.get_collection(self.settings.qdrant_collection)
        except Exception:
            self.client.create_collection(
                collection_name=self.settings.qdrant_collection,
                vectors_config=self.models_module.VectorParams(
                    size=vector_size,
                    distance=self.models_module.Distance.COSINE,
                ),
            )

    def upsert_document(self, document: ParsedDocument) -> int:
        if not self.enabled:
            return 0

        assert self.client is not None
        assert self.model is not None
        assert self.models_module is not None

        payloads: list[dict[str, object]] = []
        texts: list[str] = []

        for article in document.articles:
            if article.content.strip():
                payloads.append(
                    {
                        "id": str(uuid5(NAMESPACE_URL, article.article_id)),
                        "doc_id": document.doc_id,
                        "article_id": article.article_id,
                        "clause_id": None,
                        "level": "article",
                        "law_type": document.law_type,
                        "title": article.title,
                        "text": article.content,
                        "is_penalty_rule": bool(article.metadata.get("is_penalty_rule", False)),
                        "doc_role": document.metadata.get("doc_role"),
                        "subject_scope": article.metadata.get("subject_scope"),
                        "penalty_type": article.metadata.get("penalty_type"),
                        "fine_min": article.metadata.get("fine_min"),
                        "fine_max": article.metadata.get("fine_max"),
                    }
                )
                texts.append(article.content)

            for clause in article.clauses:
                if not clause.text.strip():
                    continue
                payloads.append(
                    {
                        "id": str(uuid5(NAMESPACE_URL, clause.clause_id)),
                        "doc_id": document.doc_id,
                        "article_id": article.article_id,
                        "clause_id": clause.clause_id,
                        "level": "clause",
                        "law_type": document.law_type,
                        "title": article.title,
                        "text": clause.text,
                        "is_penalty_rule": bool(clause.metadata.get("is_penalty_rule", False)),
                        "doc_role": document.metadata.get("doc_role"),
                        "subject_scope": clause.metadata.get("subject_scope"),
                        "penalty_type": clause.metadata.get("penalty_type"),
                        "fine_min": clause.metadata.get("fine_min"),
                        "fine_max": clause.metadata.get("fine_max"),
                    }
                )
                texts.append(clause.text)

        if not payloads:
            return 0

        embeddings = self.model.encode(texts, normalize_embeddings=True)
        points = [
            self.models_module.PointStruct(
                id=payload["id"],
                vector=vector.tolist(),
                payload={key: value for key, value in payload.items() if key != "id"},
            )
            for payload, vector in zip(payloads, embeddings, strict=True)
        ]

        self.client.upsert(collection_name=self.settings.qdrant_collection, points=points)
        return len(points)
