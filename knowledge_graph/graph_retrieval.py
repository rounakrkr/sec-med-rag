
from knowledge_graph.graph_store import GraphStore


def retrieve_graph_context(
    query,
    graph_store=None,
    max_entities=5,
    max_relationships=10
):
    """
    Retrieve relevant medical entities and their
    relationships from the Knowledge Graph.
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

    query_words = set(query.lower().split())

    matched_entities = []

    # Find entities matching the query
    for entity_id, attributes in graph.nodes(data=True):

        name = attributes.get("name", "")
        entity_words = set(str(name).lower().split())

        if not entity_words:
            continue

        # Exact phrase or word overlap
        if (
            str(name).lower() in query.lower()
            or query_words.intersection(entity_words)
        ):
            matched_entities.append({
                "entity_id": entity_id,
                **attributes
            })

    # Limit matched entities
    matched_entities = matched_entities[:max_entities]

    relationships = []
    related_entities = {}

    seen_relationships = set()

    # Retrieve connected entities and relationships
    for entity in matched_entities:

        entity_id = entity["entity_id"]

        connected_relationships = graph_store.get_relationships(
            entity_id
        )

        for relationship in connected_relationships:

            source = relationship["source"]
            target = relationship["target"]
            relation = relationship.get("relation", "")

            relationship_key = (
                source,
                target,
                relation
            )

            if relationship_key in seen_relationships:
                continue

            seen_relationships.add(relationship_key)

            relationships.append(relationship)

            # Get connected entity information
            connected_id = (
                target
                if relationship["direction"] == "outgoing"
                else source
            )

            connected_entity = graph_store.get_entity(
                connected_id
            )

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
