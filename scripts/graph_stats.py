from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from data_pipeline.db_handlers import Neo4jHandler  # noqa: E402


def main() -> None:
    handler = Neo4jHandler()
    try:
        with handler.driver.session() as session:
            node_counts = list(
                session.run(
                    """
                    MATCH (n)
                    UNWIND labels(n) AS label
                    RETURN label, count(*) AS count
                    ORDER BY count DESC, label ASC
                    """
                )
            )
            rel_counts = list(
                session.run(
                    """
                    MATCH ()-[r]->()
                    RETURN type(r) AS relationship, count(*) AS count
                    ORDER BY count DESC, relationship ASC
                    """
                )
            )
            sample_documents = list(
                session.run(
                    """
                    MATCH (d:LegalDocument)
                    RETURN d.id AS doc_id, d.title AS title, d.doc_code AS doc_code, d.official_code AS official_code
                    ORDER BY coalesce(d.official_code, d.doc_code, d.id) ASC
                    LIMIT 20
                    """
                )
            )
    finally:
        handler.close()

    payload = {
        "node_counts": [record.data() for record in node_counts],
        "relationship_counts": [record.data() for record in rel_counts],
        "sample_documents": [record.data() for record in sample_documents],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
