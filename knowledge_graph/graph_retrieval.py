import re

from knowledge_graph.graph_store import GraphStore


def _normalize_tokens(text):
    """Return lowercase word tokens, ignoring surrounding punctuation."""
    return set(re.findall(r"[a-z0-9]+", str(text).lower()))


def retrieve_graph_context(
    query,
    graph_store=None,
    max_entities=5,
    max_relationships=10
):
    """
    Retrieve entities matching query words and their connected relationships.
    This is lexical matching, not semantic entity linking.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    if not isinstance(max_entities, int) or isinstance(max_entities, bool) or max_entities <= 0:
        raise ValueError("max_entities must be positive.")

    if not isinstance(max_relationships, int) or isinstance(max_relationships, bool) or max_relationships <= 0:
        raise ValueError("max_relationships must be positive.")

    if graph_store is None:
        graph_store = GraphStore()

    graph = graph_store.graph
    query_words = _normalize_tokens(query)
    normalized_query = " ".join(query.lower().split())

    matched_entities = []
    for entity_id, attributes in graph.nodes(data=True):
        name = str(attributes.get("name", ""))
        entity_words = _normalize_tokens(name)

        if not entity_words:
            continue

        normalized_name = " ".join(name.lower().split())
        if normalized_name in normalized_query or query_words.intersection(entity_words):
            matched_entities.append({
                "entity_id": entity_id,
                **attributes
            })

    matched_entities = matched_entities[:max_entities]

    relationships = []
    related_entities = {}
    seen_relationships = set()

    for entity in matched_entities:
        connected = graph_store.get_relationships(entity["entity_id"])

        for relationship in connected:
            source = relationship["source"]
            target = relationship["target"]
            relation = relationship.get("relation", "")
            relationship_key = (source, target, relation)

            if relationship_key in seen_relationships:
                continue

            seen_relationships.add(relationship_key)
            relationships.append(relationship)

            connected_id = target if relationship["direction"] == "outgoing" else source
            connected_entity = graph_store.get_entity(connected_id)
            if connected_entity:
                related_entities[connected_id] = connected_entity

            if len(relationships) >= max_relationships:
                break

        if len(relationships) >= max_relationships:
            break

    return {
        "query": query,
        "matched_entities": matched_entities,
        "relationships": relationships,
        "related_entities": list(related_entities.values()),
        "total_entities": len(matched_entities),
        "total_relationships": len(relationships)
    }
