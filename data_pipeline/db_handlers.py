# FILE MAP — data_pipeline/db_handlers.py
#
# Vai trò: lớp persistence cho ba storage chính.
#
# `MinioHandler`: upload bytes/file, parse `minio://bucket/object`, tạo presigned
# download URL public, copy object staging -> published. Prefix object do Settings
# quyết định (`docs/staging`, `docs/published`, `docs/exports`).
#
# `MongoHandler`: mở collections `legal_documents`, `articles`, `clauses`,
# `ingestion_jobs`, `chat_sessions`, `chat_turns`, `auth_sessions`; các upsert dùng
# ID ổn định để chạy lại ingestion không tạo bản ghi trùng.
#
# `Neo4jHandler`: tạo constraint cho LegalDocument/Article/Clause và MERGE node;
# lưu metadata, publication/lifecycle, MinIO URL và các relation pháp lý. Đây là
# nguồn graph expansion cho query product.
#
# Trạng thái persistence không có transaction xuyên Mongo/Neo4j/MinIO/Qdrant;
# pipeline phải bắt exception và ghi `failed`, nên khi debug cần kiểm tra từng store.

from __future__ import annotations

from datetime import timedelta
from io import BytesIO
import json
from urllib.parse import urlparse, urlunparse

from minio import Minio
from minio.commonconfig import CopySource
from neo4j import GraphDatabase
from pymongo import MongoClient

from data_pipeline.config import Settings, get_settings
from data_pipeline.models import ArticleChunk, ClauseChunk, ParsedDocument


class MinioHandler:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.client = self._build_client(self.settings.minio_endpoint, secure=self.settings.minio_secure)
        if not self.client.bucket_exists(self.settings.minio_bucket):
            self.client.make_bucket(self.settings.minio_bucket)

    def _build_client(self, endpoint: str, *, secure: bool) -> Minio:
        return Minio(
            endpoint,
            access_key=self.settings.minio_access_key,
            secret_key=self.settings.minio_secret_key,
            secure=secure,
        )

    def upload_file(self, file_path: str, object_name: str) -> str:
        self.client.fput_object(self.settings.minio_bucket, object_name, file_path)
        return f"minio://{self.settings.minio_bucket}/{object_name}"

    def upload_bytes(
        self,
        payload: bytes,
        object_name: str,
        *,
        content_type: str = "text/plain; charset=utf-8",
    ) -> str:
        data = BytesIO(payload)
        self.client.put_object(
            self.settings.minio_bucket,
            object_name,
            data=data,
            length=len(payload),
            content_type=content_type,
        )
        return f"minio://{self.settings.minio_bucket}/{object_name}"

    @staticmethod
    def parse_minio_url(minio_url: str | None) -> tuple[str, str] | None:
        if not minio_url or not minio_url.startswith("minio://"):
            return None

        payload = minio_url[len("minio://") :]
        bucket, separator, object_name = payload.partition("/")
        if not separator or not bucket or not object_name:
            return None
        return bucket, object_name

    def build_download_url(self, minio_url: str | None, *, expires_hours: int = 24) -> str | None:
        parsed = self.parse_minio_url(minio_url)
        if parsed is None:
            return None

        bucket, object_name = parsed
        internal_url = self.client.presigned_get_object(
            bucket,
            object_name,
            expires=timedelta(hours=expires_hours),
        )
        public_endpoint = self.settings.minio_public_endpoint
        internal_endpoint = f"{'https' if self.settings.minio_secure else 'http'}://{self.settings.minio_endpoint}"
        internal_parts = urlparse(internal_url)
        public_parts = urlparse(public_endpoint)
        if not public_parts.scheme or not public_parts.netloc:
            return internal_url
        return urlunparse(
            (
                public_parts.scheme,
                public_parts.netloc,
                internal_parts.path,
                internal_parts.params,
                internal_parts.query,
                internal_parts.fragment,
            )
        )

    def copy_object(self, source_minio_url: str | None, target_object_name: str) -> str:
        parsed = self.parse_minio_url(source_minio_url)
        if parsed is None:
            raise ValueError("Source MinIO URL is missing or invalid.")
        bucket, object_name = parsed
        self.client.copy_object(
            bucket,
            target_object_name,
            CopySource(bucket, object_name),
        )
        return f"minio://{bucket}/{target_object_name}"


class MongoHandler:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.client = MongoClient(self.settings.mongo_uri)
        self.db = self.client[self.settings.mongo_database]
        self.doc_collection = self.db["legal_documents"]
        self.article_collection = self.db["articles"]
        self.clause_collection = self.db["clauses"]
        self.ingestion_job_collection = self.db["ingestion_jobs"]
        self.chat_session_collection = self.db["chat_sessions"]
        self.chat_turn_collection = self.db["chat_turns"]
        self.auth_session_collection = self.db["auth_sessions"]

    def upsert_document(self, document: ParsedDocument) -> None:
        self.doc_collection.update_one(
            {"doc_id": document.doc_id},
            {"$set": document.to_mongo_document()},
            upsert=True,
        )

    def update_document_status(self, doc_id: str, status: str, error_message: str | None = None) -> None:
        payload = {"status": status}
        if error_message:
            payload["error_message"] = error_message
        self.doc_collection.update_one({"doc_id": doc_id}, {"$set": payload}, upsert=True)

    def update_document_lifecycle(self, doc_id: str, payload: dict[str, object]) -> None:
        if not payload:
            return
        self.doc_collection.update_one({"doc_id": doc_id}, {"$set": payload}, upsert=False)

    def upsert_ingestion_job(self, task_id: str, payload: dict[str, object]) -> None:
        self.ingestion_job_collection.update_one(
            {"task_id": task_id},
            {"$set": payload},
            upsert=True,
        )

    def update_ingestion_job(self, task_id: str, payload: dict[str, object]) -> None:
        if not payload:
            return
        self.ingestion_job_collection.update_one({"task_id": task_id}, {"$set": payload}, upsert=True)

    def upsert_articles(self, document: ParsedDocument) -> None:
        for article in document.articles:
            self.article_collection.update_one(
                {"article_id": article.article_id},
                {"$set": article.to_mongo_document()},
                upsert=True,
            )
            self.upsert_clauses(article.clauses)

    def upsert_clauses(self, clauses: list[ClauseChunk]) -> None:
        for clause in clauses:
            self.clause_collection.update_one(
                {"clause_id": clause.clause_id},
                {"$set": clause.to_mongo_document()},
                upsert=True,
            )

    def close(self) -> None:
        self.client.close()


class Neo4jHandler:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.driver = GraphDatabase.driver(
            self.settings.neo4j_uri,
            auth=(self.settings.neo4j_user, self.settings.neo4j_password),
        )
        self._ensure_constraints()

    def _ensure_constraints(self) -> None:
        queries = [
            "CREATE CONSTRAINT legal_document_id IF NOT EXISTS FOR (n:LegalDocument) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT article_id IF NOT EXISTS FOR (n:Article) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT clause_id IF NOT EXISTS FOR (n:Clause) REQUIRE n.id IS UNIQUE",
        ]
        with self.driver.session() as session:
            for query in queries:
                session.run(query)

    def close(self) -> None:
        self.driver.close()

    def upsert_document(self, document: ParsedDocument) -> None:
        query = """
        MERGE (d:LegalDocument {id: $doc_id})
        SET d.code = $doc_code,
            d.title = $title,
            d.law_type = $law_type,
            d.status = $status,
            d.doc_type = $doc_type,
            d.issuing_body = $issuing_body,
            d.issued_date = $issued_date,
            d.legal_domain = $legal_domain,
            d.collection_title = $collection_title,
            d.collection_key = $collection_key,
            d.minio_url = $minio_url,
            d.effective_date = $effective_date,
            d.expiry_date = $expiry_date,
            d.lifecycle_status = $lifecycle_status,
            d.publication_status = $publication_status,
            d.publication_note = $publication_note,
            d.publication_updated_at = $publication_updated_at,
            d.published_at = $published_at,
            d.replaced_by_doc_id = $replaced_by_doc_id,
            d.replaces_doc_ids_json = $replaces_doc_ids_json,
            d.version_group = $version_group,
            d.doc_role = $doc_role,
            d.official_code = $official_code,
            d.official_title = $official_title,
            d.metadata_json = $metadata_json
        """
        with self.driver.session() as session:
            session.run(
                query,
                doc_id=document.doc_id,
                doc_code=document.doc_code,
                title=document.title,
                law_type=document.law_type,
                status=document.status,
                doc_type=document.metadata.get("doc_type"),
                issuing_body=document.metadata.get("issuing_body"),
                issued_date=document.metadata.get("issued_date"),
                legal_domain=document.metadata.get("legal_domain"),
                collection_title=document.metadata.get("collection_title"),
                collection_key=document.metadata.get("collection_key"),
                minio_url=document.minio_url,
                effective_date=document.effective_date or document.metadata.get("effective_date"),
                expiry_date=document.expiry_date or document.metadata.get("expiry_date"),
                lifecycle_status=document.lifecycle_status or document.metadata.get("lifecycle_status") or "active",
                publication_status=document.publication_status or document.metadata.get("publication_status") or "review_pending",
                publication_note=document.publication_note or document.metadata.get("publication_note"),
                publication_updated_at=document.publication_updated_at or document.metadata.get("publication_updated_at"),
                published_at=document.published_at or document.metadata.get("published_at"),
                replaced_by_doc_id=document.replaced_by_doc_id or document.metadata.get("replaced_by_doc_id"),
                replaces_doc_ids_json=json.dumps(
                    document.replaces_doc_ids or document.metadata.get("replaces_doc_ids", []),
                    ensure_ascii=False,
                ),
                version_group=document.version_group or document.metadata.get("version_group") or document.metadata.get("official_code") or document.doc_code,
                doc_role=document.metadata.get("doc_role"),
                official_code=document.metadata.get("official_code"),
                official_title=document.metadata.get("official_title"),
                metadata_json=json.dumps(document.metadata, ensure_ascii=False),
            )

    def update_document_lifecycle(self, doc_id: str, payload: dict[str, object]) -> None:
        if not payload:
            return

        query = """
        MATCH (d:LegalDocument {id: $doc_id})
        SET d.effective_date = $effective_date,
            d.expiry_date = $expiry_date,
            d.lifecycle_status = $lifecycle_status,
            d.replaced_by_doc_id = $replaced_by_doc_id,
            d.replaces_doc_ids_json = $replaces_doc_ids_json,
            d.version_group = $version_group
        """
        with self.driver.session() as session:
            session.run(
                query,
                doc_id=doc_id,
                effective_date=payload.get("effective_date"),
                expiry_date=payload.get("expiry_date"),
                lifecycle_status=payload.get("lifecycle_status"),
                replaced_by_doc_id=payload.get("replaced_by_doc_id"),
                replaces_doc_ids_json=json.dumps(payload.get("replaces_doc_ids", []), ensure_ascii=False),
                version_group=payload.get("version_group"),
            )

    def update_document_publication(self, doc_id: str, payload: dict[str, object]) -> None:
        if not payload:
            return

        query = """
        MATCH (d:LegalDocument {id: $doc_id})
        SET d.publication_status = $publication_status,
            d.publication_note = $publication_note,
            d.publication_updated_at = $publication_updated_at,
            d.published_at = $published_at,
            d.minio_url = $minio_url
        """
        with self.driver.session() as session:
            session.run(
                query,
                doc_id=doc_id,
                publication_status=payload.get("publication_status"),
                publication_note=payload.get("publication_note"),
                publication_updated_at=payload.get("publication_updated_at"),
                published_at=payload.get("published_at"),
                minio_url=payload.get("minio_url"),
            )

    def upsert_article(self, article: ArticleChunk, document: ParsedDocument) -> None:
        query = """
        MERGE (a:Article {id: $article_id})
        SET a.article_number = $article_number,
            a.title = $title,
            a.order = $order,
            a.law_type = $law_type,
            a.is_penalty_rule = $is_penalty_rule,
            a.penalty_type = $penalty_type,
            a.violator_scope = $violator_scope,
            a.subject_scope = $subject_scope,
            a.mentioned_parties_json = $mentioned_parties_json,
            a.fine_min = $fine_min,
            a.fine_max = $fine_max,
            a.fine_conditions_json = $fine_conditions_json,
            a.remedy_measure = $remedy_measure,
            a.metadata_json = $metadata_json
        WITH a
        MATCH (d:LegalDocument {id: $doc_id})
        MERGE (a)-[:BELONGS_TO]->(d)
        """
        with self.driver.session() as session:
            session.run(
                query,
                article_id=article.article_id,
                article_number=article.article_number,
                title=article.title,
                order=article.order,
                law_type=article.law_type,
                is_penalty_rule=bool(article.metadata.get("is_penalty_rule", False)),
                penalty_type=article.metadata.get("penalty_type"),
                violator_scope=article.metadata.get("violator_scope"),
                subject_scope=article.metadata.get("subject_scope"),
                mentioned_parties_json=json.dumps(article.metadata.get("mentioned_parties", []), ensure_ascii=False),
                fine_min=article.metadata.get("fine_min"),
                fine_max=article.metadata.get("fine_max"),
                fine_conditions_json=json.dumps(article.metadata.get("fine_conditions", []), ensure_ascii=False),
                remedy_measure=article.metadata.get("remedy_measure"),
                metadata_json=json.dumps(article.metadata, ensure_ascii=False),
                doc_id=document.doc_id,
            )

    def upsert_clause(self, clause: ClauseChunk, article: ArticleChunk) -> None:
        query = """
        MERGE (c:Clause {id: $clause_id})
        SET c.clause_number = $clause_number,
            c.order = $order,
            c.law_type = $law_type,
            c.is_penalty_rule = $is_penalty_rule,
            c.penalty_type = $penalty_type,
            c.violator_scope = $violator_scope,
            c.subject_scope = $subject_scope,
            c.mentioned_parties_json = $mentioned_parties_json,
            c.fine_min = $fine_min,
            c.fine_max = $fine_max,
            c.fine_conditions_json = $fine_conditions_json,
            c.remedy_measure = $remedy_measure,
            c.penalty_rule_count = $penalty_rule_count,
            c.metadata_json = $metadata_json
        WITH c
        MATCH (a:Article {id: $article_id})
        MERGE (c)-[:BELONGS_TO]->(a)
        """
        with self.driver.session() as session:
            session.run(
                query,
                clause_id=clause.clause_id,
                clause_number=clause.clause_number,
                order=clause.order,
                law_type=clause.law_type,
                is_penalty_rule=bool(clause.metadata.get("is_penalty_rule", False)),
                penalty_type=clause.metadata.get("penalty_type"),
                violator_scope=clause.metadata.get("violator_scope"),
                subject_scope=clause.metadata.get("subject_scope"),
                mentioned_parties_json=json.dumps(clause.metadata.get("mentioned_parties", []), ensure_ascii=False),
                fine_min=clause.metadata.get("fine_min"),
                fine_max=clause.metadata.get("fine_max"),
                fine_conditions_json=json.dumps(clause.metadata.get("fine_conditions", []), ensure_ascii=False),
                remedy_measure=clause.metadata.get("remedy_measure"),
                penalty_rule_count=clause.metadata.get("penalty_rule_count"),
                metadata_json=json.dumps(clause.metadata, ensure_ascii=False),
                article_id=article.article_id,
            )

    def upsert_penalizes_relation(self, relation: dict[str, object]) -> None:
        query = """
        MATCH (source {id: $source_id})
        MATCH (target {id: $target_id})
        MERGE (source)-[r:PENALIZES {rule_id: $rule_id}]->(target)
        SET r.confidence = $confidence,
            r.source_point_number = $source_point_number,
            r.review_required = $review_required,
            r.penalty_type = $penalty_type,
            r.violator_scope = $violator_scope,
            r.subject_scope = $subject_scope,
            r.mentioned_parties_json = $mentioned_parties_json,
            r.fine_min = $fine_min,
            r.fine_max = $fine_max,
            r.fine_conditions_json = $fine_conditions_json,
            r.remedy_measure = $remedy_measure,
            r.match_score = $match_score,
            r.evidence_text = $evidence_text,
            r.match_reasons = $match_reasons_json,
            r.shared_terms = $shared_terms_json
        """
        with self.driver.session() as session:
            session.run(
                query,
                source_id=relation.get("source_node"),
                target_id=relation.get("target_node"),
                rule_id=relation.get("source_rule_id"),
                source_point_number=relation.get("source_point_number"),
                confidence=relation.get("confidence"),
                review_required=relation.get("review_required"),
                penalty_type=relation.get("penalty_type"),
                violator_scope=relation.get("violator_scope"),
                subject_scope=relation.get("subject_scope"),
                mentioned_parties_json=json.dumps(relation.get("mentioned_parties", []), ensure_ascii=False),
                fine_min=relation.get("fine_min"),
                fine_max=relation.get("fine_max"),
                fine_conditions_json=json.dumps(relation.get("fine_conditions", []), ensure_ascii=False),
                remedy_measure=relation.get("remedy_measure"),
                match_score=relation.get("match_score"),
                evidence_text=relation.get("evidence_text"),
                match_reasons_json=json.dumps(relation.get("match_reasons", []), ensure_ascii=False),
                shared_terms_json=json.dumps(relation.get("shared_terms", []), ensure_ascii=False),
            )

    def delete_all_penalizes_relations(self) -> None:
        query = "MATCH ()-[r:PENALIZES]->() DELETE r"
        with self.driver.session() as session:
            session.run(query)

    def attach_artifact_graph_binding(
        self,
        system_node_id: str,
        *,
        dataset_key: str,
        artifact_node_id: str,
        artifact_node_type: str,
        title: str | None = None,
        metadata: dict[str, object] | None = None,
    ) -> bool:
        query = """
        MATCH (n {id: $system_node_id})
        SET n.artifact_graph_dataset = $dataset_key,
            n.artifact_graph_node_id = $artifact_node_id,
            n.artifact_graph_node_type = $artifact_node_type,
            n.artifact_graph_title = $title,
            n.artifact_graph_metadata_json = $metadata_json
        RETURN count(n) AS matched
        """
        with self.driver.session() as session:
            record = session.run(
                query,
                system_node_id=system_node_id,
                dataset_key=dataset_key,
                artifact_node_id=artifact_node_id,
                artifact_node_type=artifact_node_type,
                title=title,
                metadata_json=json.dumps(metadata or {}, ensure_ascii=False),
            ).single()
        return bool(record and int(record.get("matched") or 0) > 0)

    def attach_artifact_graph_bindings_batch(self, rows: list[dict[str, object]]) -> int:
        if not rows:
            return 0
        query = """
        UNWIND $rows AS row
        MATCH (n {id: row.system_node_id})
        SET n.artifact_graph_dataset = row.dataset_key,
            n.artifact_graph_node_id = row.artifact_node_id,
            n.artifact_graph_node_type = row.artifact_node_type,
            n.artifact_graph_title = row.title,
            n.artifact_graph_metadata_json = row.metadata_json
        RETURN count(n) AS matched
        """
        with self.driver.session() as session:
            record = session.run(query, rows=rows).single()
        return int(record.get("matched") or 0) if record else 0

    def upsert_graph_relation(
        self,
        source_id: str,
        target_id: str,
        relation_type: str,
        *,
        metadata: dict[str, object] | None = None,
    ) -> None:
        allowed_relation_types = {
            "HAS_ARTICLE",
            "HAS_CLAUSE",
            "BELONGS_TO",
            "CITES",
            "IMPLEMENTS",
            "AMENDS_SUPPLEMENTS",
            "REPEALS",
            "RELATED_TO",
            "UNKNOWN",
        }
        normalized_relation_type = relation_type.strip().upper()
        if normalized_relation_type not in allowed_relation_types:
            raise ValueError(f"Unsupported graph relation type: {relation_type}")

        query = f"""
        MATCH (source {{id: $source_id}})
        MATCH (target {{id: $target_id}})
        MERGE (source)-[r:{normalized_relation_type}]->(target)
        SET r.metadata_json = $metadata_json
        """
        with self.driver.session() as session:
            session.run(
                query,
                source_id=source_id,
                target_id=target_id,
                metadata_json=json.dumps(metadata or {}, ensure_ascii=False),
            )

    def upsert_graph_relations_batch(
        self,
        relation_type: str,
        rows: list[dict[str, object]],
    ) -> int:
        if not rows:
            return 0
        allowed_relation_types = {
            "HAS_ARTICLE",
            "HAS_CLAUSE",
            "BELONGS_TO",
            "CITES",
            "IMPLEMENTS",
            "AMENDS_SUPPLEMENTS",
            "REPEALS",
            "RELATED_TO",
            "UNKNOWN",
        }
        normalized_relation_type = relation_type.strip().upper()
        if normalized_relation_type not in allowed_relation_types:
            raise ValueError(f"Unsupported graph relation type: {relation_type}")

        query = f"""
        UNWIND $rows AS row
        MATCH (source {{id: row.source_id}})
        MATCH (target {{id: row.target_id}})
        MERGE (source)-[r:{normalized_relation_type}]->(target)
        SET r.metadata_json = row.metadata_json
        RETURN count(r) AS relation_count
        """
        with self.driver.session() as session:
            record = session.run(query, rows=rows).single()
        return int(record.get("relation_count") or 0) if record else 0

    def upsert_document_relation(
        self,
        source_doc_id: str,
        target_doc_id: str,
        relation_type: str,
        *,
        metadata: dict[str, object] | None = None,
    ) -> None:
        allowed_relation_types = {
            "CITES",
            "IMPLEMENTS",
            "AMENDS_SUPPLEMENTS",
            "REPEALS",
            "RELATED_TO",
            "UNKNOWN",
        }
        normalized_relation_type = relation_type.strip().upper()
        if normalized_relation_type not in allowed_relation_types:
            raise ValueError(f"Unsupported document relation type: {relation_type}")

        query = f"""
        MATCH (source:LegalDocument {{id: $source_doc_id}})
        MATCH (target:LegalDocument {{id: $target_doc_id}})
        MERGE (source)-[r:{normalized_relation_type}]->(target)
        SET r.metadata_json = $metadata_json
        """
        with self.driver.session() as session:
            session.run(
                query,
                source_doc_id=source_doc_id,
                target_doc_id=target_doc_id,
                metadata_json=json.dumps(metadata or {}, ensure_ascii=False),
            )
