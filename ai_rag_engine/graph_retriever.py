from __future__ import annotations

import json

from neo4j import GraphDatabase

from ai_rag_engine.config import RagSettings, get_settings
from ai_rag_engine.types import GraphExpansion, GraphNeighbor


class LawGraphRetriever:
    def __init__(self, settings: RagSettings | None = None):
        self.settings = settings or get_settings()
        self.driver = GraphDatabase.driver(
            self.settings.pipeline.neo4j_uri,
            auth=(self.settings.pipeline.neo4j_user, self.settings.pipeline.neo4j_password),
        )

    def close(self) -> None:
        self.driver.close()

    def expand_from_article_ids(self, article_ids: list[str]) -> GraphExpansion:
        if not article_ids:
            return GraphExpansion()

        query = """
        MATCH (a:Article)
        WHERE a.id IN $article_ids
        OPTIONAL MATCH (a)-[:BELONGS_TO]->(d:LegalDocument)
        OPTIONAL MATCH (c:Clause)-[:BELONGS_TO]->(a)
        RETURN a.id AS article_id,
               a.article_number AS article_number,
               a.title AS article_title,
               d.id AS doc_id,
               d.title AS doc_title,
               d.code AS doc_code,
               collect(DISTINCT c.id)[..$clause_limit] AS clause_ids
        """

        expansion = GraphExpansion()
        with self.driver.session() as session:
            records = session.run(
                query,
                article_ids=article_ids,
                clause_limit=self.settings.graph_clause_limit,
            ).data()

        for record in records:
            article_id = record["article_id"]
            expansion.article_documents[article_id] = {
                "article_number": record.get("article_number"),
                "article_title": record.get("article_title"),
                "doc_id": record.get("doc_id"),
                "doc_title": record.get("doc_title"),
                "doc_code": record.get("doc_code"),
                "clause_ids": record.get("clause_ids") or [],
            }
            if record.get("doc_id"):
                expansion.neighbors.append(
                    GraphNeighbor(
                        source_id=article_id,
                        source_label="Article",
                        target_id=record["doc_id"],
                        target_label="LegalDocument",
                        relationship="BELONGS_TO",
                    )
                )
            for clause_id in record.get("clause_ids") or []:
                expansion.neighbors.append(
                    GraphNeighbor(
                        source_id=clause_id,
                        source_label="Clause",
                        target_id=article_id,
                        target_label="Article",
                        relationship="BELONGS_TO",
                    )
                )
        self._append_penalty_relations(expansion, article_ids)
        return expansion

    def _append_penalty_relations(self, expansion: GraphExpansion, article_ids: list[str]) -> None:
        records = self.list_penalty_relations(article_ids=article_ids)

        for record in records:
            source_article_id = record.get("source_article_id")
            if source_article_id:
                expansion.article_documents.setdefault(
                    source_article_id,
                    {
                        "article_number": record.get("source_article_number"),
                        "article_title": record.get("source_article_title"),
                        "doc_id": record.get("source_doc_id"),
                        "doc_title": record.get("source_doc_title"),
                        "doc_code": record.get("source_doc_code"),
                        "clause_ids": [],
                    },
                )
            expansion.neighbors.append(
                GraphNeighbor(
                    source_id=record["source_id"],
                    source_label=record.get("source_label") or "Unknown",
                    target_id=record["target_article_id"],
                    target_label="Article",
                    relationship="PENALIZES",
                )
            )
            expansion.penalty_relations.append(record)

    def list_penalty_relations(self, *, article_ids: list[str] | None = None) -> list[dict[str, object]]:
        article_filter = "WHERE target.id IN $article_ids" if article_ids else ""
        query = f"""
        MATCH (source)-[r:PENALIZES]->(target:Article)
        {article_filter}
        OPTIONAL MATCH (source)-[:BELONGS_TO]->(source_parent_article:Article)
        WITH source, r, target,
             CASE WHEN 'Article' IN labels(source) THEN source ELSE source_parent_article END AS source_article
        OPTIONAL MATCH (source_article)-[:BELONGS_TO]->(source_doc:LegalDocument)
        OPTIONAL MATCH (target)-[:BELONGS_TO]->(target_doc:LegalDocument)
        RETURN source.id AS source_id,
               labels(source)[0] AS source_label,
               source.clause_number AS source_clause_number,
               source_article.id AS source_article_id,
               source_article.article_number AS source_article_number,
               source_article.title AS source_article_title,
               source_doc.id AS source_doc_id,
               source_doc.title AS source_doc_title,
               source_doc.code AS source_doc_code,
               target.id AS target_article_id,
               target.article_number AS target_article_number,
               target.title AS target_article_title,
               target_doc.id AS target_doc_id,
               target_doc.title AS target_doc_title,
               target_doc.code AS target_doc_code,
               r.rule_id AS rule_id,
               r.confidence AS confidence,
               r.review_required AS review_required,
               r.penalty_type AS penalty_type,
               r.violator_scope AS violator_scope,
               r.subject_scope AS subject_scope,
               r.mentioned_parties_json AS mentioned_parties_json,
               r.fine_min AS fine_min,
               r.fine_max AS fine_max,
               r.fine_conditions_json AS fine_conditions_json,
               r.remedy_measure AS remedy_measure,
               r.match_score AS match_score,
               r.evidence_text AS evidence_text
        """

        with self.driver.session() as session:
            params = {"article_ids": article_ids} if article_ids else {}
            records = session.run(query, **params).data()

        penalty_relations: list[dict[str, object]] = []
        for record in records:
            penalty_relations.append(
                {
                    "source_id": record.get("source_id"),
                    "source_label": record.get("source_label"),
                    "source_clause_number": record.get("source_clause_number"),
                    "source_article_id": record.get("source_article_id"),
                    "source_article_number": record.get("source_article_number"),
                    "source_article_title": record.get("source_article_title"),
                    "source_doc_id": record.get("source_doc_id"),
                    "source_doc_title": record.get("source_doc_title"),
                    "source_doc_code": record.get("source_doc_code"),
                    "target_article_id": record.get("target_article_id"),
                    "target_article_number": record.get("target_article_number"),
                    "target_article_title": record.get("target_article_title"),
                    "target_doc_id": record.get("target_doc_id"),
                    "target_doc_title": record.get("target_doc_title"),
                    "target_doc_code": record.get("target_doc_code"),
                    "rule_id": record.get("rule_id"),
                    "confidence": record.get("confidence"),
                    "review_required": record.get("review_required"),
                    "penalty_type": record.get("penalty_type"),
                    "violator_scope": record.get("violator_scope"),
                    "subject_scope": record.get("subject_scope"),
                    "mentioned_parties": json.loads(record.get("mentioned_parties_json") or "[]"),
                    "fine_min": record.get("fine_min"),
                    "fine_max": record.get("fine_max"),
                    "fine_conditions": json.loads(record.get("fine_conditions_json") or "[]"),
                    "remedy_measure": record.get("remedy_measure"),
                    "match_score": record.get("match_score"),
                    "evidence_text": record.get("evidence_text"),
                }
            )
        return penalty_relations

    def get_graph_data_for_ui(self, limit: int | None = None) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        query = """
        MATCH (n)-[r]->(m)
        RETURN n.id AS source,
               labels(n)[0] AS source_label,
               m.id AS target,
               labels(m)[0] AS target_label,
               type(r) AS rel_type
        LIMIT $limit
        """

        nodes: list[dict[str, str]] = []
        edges: list[dict[str, str]] = []
        node_ids: set[str] = set()

        with self.driver.session() as session:
            records = session.run(query, limit=limit or self.settings.graph_preview_limit).data()

        for record in records:
            if record["source"] not in node_ids:
                nodes.append({"id": record["source"], "label": record["source_label"]})
                node_ids.add(record["source"])
            if record["target"] not in node_ids:
                nodes.append({"id": record["target"], "label": record["target_label"]})
                node_ids.add(record["target"])
            edges.append(
                {
                    "source": record["source"],
                    "target": record["target"],
                    "label": record["rel_type"],
                }
            )
        return nodes, edges
