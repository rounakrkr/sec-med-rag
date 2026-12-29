
import json
import hashlib
from pathlib import Path
from itertools import combinations

from knowledge_graph.graph_store import GraphStore


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed" / "metadata_chunks.json"
)


def make_entity_id(name):
    """Generate a stable ID for a medical concept."""

    normalized = name.lower().strip()

    digest = hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()[:16]

    return f"MED_{digest}"


def build_knowledge_graph(chunks, graph_store):
    """
    Build an initial concept co-occurrence graph
    from the existing metadata pipeline.
    """

    processed_entities = set()
    processed_relationships = set()

    for chunk in chunks:

        metadata = chunk.get("metadata", {})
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

            if entity_id not in processed_entities:

                graph_store.add_entity(
                    entity_id,
                    keyword,
                    "medical_concept",
                    source_pmids=[],
                    source_chunk_ids=[]
                )

                processed_entities.add(entity_id)

            attributes = graph_store.graph.nodes[entity_id]

            if pmid and pmid not in attributes["source_pmids"]:
                attributes["source_pmids"].append(pmid)

            if chunk_id and chunk_id not in attributes["source_chunk_ids"]:
                attributes["source_chunk_ids"].append(chunk_id)

        # Co-occurrence relationships, not causal relationships
        for source, target in combinations(sorted(set(entity_ids)), 2):

            relationship_key = (source, target)

            if relationship_key in processed_relationships:
                continue

            graph_store.add_relationship(
                source,
                target,
                "co_occurs_with",
                source_pmid=pmid,
                source_chunk_id=chunk_id
            )

            processed_relationships.add(relationship_key)

    graph_store.save()

    return graph_store.get_stats()


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not isinstance(chunks, list):
        raise ValueError("Expected a list of chunks.")

    graph_store = GraphStore()

    stats = build_knowledge_graph(
        chunks,
        graph_store
    )

    print("Knowledge Graph construction completed.")
    print("Entities:", stats["total_entities"])
    print("Relationships:", stats["total_relationships"])


if __name__ == "__main__":
    main()
