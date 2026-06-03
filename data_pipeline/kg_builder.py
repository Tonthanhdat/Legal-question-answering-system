from __future__ import annotations

from data_pipeline.db_handlers import Neo4jHandler
from data_pipeline.models import ParsedDocument


class KnowledgeGraphBuilder:
    def __init__(self, neo4j_handler: Neo4jHandler):
        self.neo4j_handler = neo4j_handler

    def sync_document(self, document: ParsedDocument) -> None:
        self.neo4j_handler.upsert_document(document)
        for article in document.articles:
            self.neo4j_handler.upsert_article(article, document)
            for clause in article.clauses:
                self.neo4j_handler.upsert_clause(clause, article)
