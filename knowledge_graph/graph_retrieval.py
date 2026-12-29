import re

from knowledge_graph.graph_store import GraphStore


def _normalize_tokens(text):
    """Return lowercase word tokens, ignoring surrounding punctuation."""
    return re.findall(r"[a-z0-9]+", str(text).lower())


def _contains_phrase(query_tokens, entity_tokens):
    """Check for a whole-token phrase, never a substring inside another word."""
    if not entity_tokens or len(entity_tokens) > len(query_tokens):
        return False

    width = len(entity_tokens)
    return any(
        query_tokens[index:index + width] == entity_tokens
        for index in range(len(query_tokens) - width + 1)
    )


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
    query_tokens = _normalize_tokens(query)
    query_words = set(query_tokens)

    matched_entities = []
    for entity_id, attributes in graph.nodes(data=True):
        name = str(attributes.get("name", ""))
        entity_tokens = _normalize_tokens(name)
        entity_words = set(entity_tokens)

        if not entity_tokens:
            continue

        # Whole-token phrase matching prevents "risk" matching "brisk".
        if _contains_phrase(query_tokens, entity_tokens) or query_words.intersection(entity_words):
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


def retrieve_triples(query, graph_store=None):
    """Return graph matches as [subject, predicate, object] triples."""
    context = retrieve_graph_context(query, graph_store=graph_store)
    names = {
        entity["entity_id"]: entity.get("name", entity["entity_id"])
        for entity in context["matched_entities"] + context["related_entities"]
    }
    return [
        [
            names.get(edge["source"], edge["source"]),
            edge.get("relation", "related_to"),
            names.get(edge["target"], edge["target"]),
        ]
        for edge in context["relationships"]
    ]
