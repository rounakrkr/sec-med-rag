import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from knowledge_graph.graph_store import GraphStore  # noqa: E402


INPUT_FILE = BASE_DIR / "data" / "processed" / "metadata_chunks.json"


def make_entity_id(name):
    """Generate a stable ID for a medical concept."""
    normalized = str(name).lower().strip()
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
    return f"MED_{digest}"


def build_knowledge_graph(chunks, graph_store):
    """
    Rebuild an initial concept co-occurrence graph from metadata keywords.

    The graph is rebuilt from the supplied chunks on every call, so repeated
    runs do not accumulate duplicate edges. Evidence from every chunk is
    retained on each entity and relationship.
    """
    if not isinstance(chunks, list):
        raise TypeError("chunks must be a list.")

    # Rebuild rather than append to an old graph. This makes the operation
    # repeatable and avoids duplicate relationships on subsequent runs.
    graph_store.graph.clear()

    entities = {}
    relationships = {}

    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue

        metadata = chunk.get("metadata") or {}
        if not isinstance(metadata, dict):
            continue

        keywords = metadata.get("keywords", [])
        if not isinstance(keywords, list):
            continue

        keywords = sorted({
            str(keyword).lower().strip()
            for keyword in keywords
            if str(keyword).strip()
        })

        chunk_id = str(chunk.get("chunk_id", ""))
        pmid = str(chunk.get("pmid", ""))

        entity_ids = []
        for keyword in keywords:
            entity_id = make_entity_id(keyword)
            entity_ids.append(entity_id)

            entity = entities.setdefault(entity_id, {
                "name": keyword,
                "entity_type": "medical_concept",
                "source_pmids": [],
                "source_chunk_ids": [],
            })

            if pmid and pmid not in entity["source_pmids"]:
                entity["source_pmids"].append(pmid)
            if chunk_id and chunk_id not in entity["source_chunk_ids"]:
                entity["source_chunk_ids"].append(chunk_id)

        # Order co-occurrence pairs deterministically by normalized concept name.
        unique_entity_ids = sorted(
            set(entity_ids),
            key=lambda eid: entities[eid]["name"],
        )
        for source, target in combinations(unique_entity_ids, 2):
            relationship = relationships.setdefault((source, target), {
                "source_pmids": [],
                "source_chunk_ids": [],
            })
            if pmid and pmid not in relationship["source_pmids"]:
                relationship["source_pmids"].append(pmid)
            if chunk_id and chunk_id not in relationship["source_chunk_ids"]:
                relationship["source_chunk_ids"].append(chunk_id)

    for entity_id, attributes in entities.items():
        graph_store.add_entity(entity_id, **attributes)

    for (source, target), attributes in relationships.items():
        graph_store.add_relationship(
            source,
            target,
            "co_occurs_with",
            **attributes,
        )

    graph_store.save()
    return graph_store.get_stats()


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not isinstance(chunks, list):
        raise ValueError("Expected a list of chunks.")

    graph_store = GraphStore()
    stats = build_knowledge_graph(chunks, graph_store)

    print("Knowledge Graph construction completed.")
    print("Entities:", stats["total_entities"])
    print("Relationships:", stats["total_relationships"])


if __name__ == "__main__":
    main()
