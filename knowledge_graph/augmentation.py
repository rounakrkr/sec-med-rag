
def augment_context(
    retrieval_context,
    graph_context,
    max_graph_chars=4000
):
    """
    Combine retrieved medical research context
    with Knowledge Graph information.

    Args:
        retrieval_context: Output from build_context().
        graph_context: Output from retrieve_graph_context().
        max_graph_chars: Maximum characters for graph information.

    Returns:
        Augmented context with research and graph knowledge.
    """

    if not isinstance(retrieval_context, dict):
        raise TypeError("retrieval_context must be a dictionary.")

    if not isinstance(graph_context, dict):
        raise TypeError("graph_context must be a dictionary.")

    if not isinstance(max_graph_chars, int) or isinstance(max_graph_chars, bool) or max_graph_chars <= 0:
        raise ValueError("max_graph_chars must be positive.")

    original_context = retrieval_context.get("context", "")

    if not isinstance(original_context, str):
        raise ValueError("Research context must be a string.")

    entities = graph_context.get("matched_entities", [])
    relationships = graph_context.get("relationships", [])
    related_entities = graph_context.get("related_entities", [])

    graph_parts = []
    total_chars = 0

    # Add matched medical entities
    if entities:
        graph_parts.append("Matched Medical Entities:")

        for entity in entities:

            name = entity.get("name", "Unknown")
            entity_type = entity.get("entity_type", "Unknown")

            line = f"- {name} (Type: {entity_type})"

            if total_chars + len(line) > max_graph_chars:
                break

            graph_parts.append(line)
            total_chars += len(line)

    # Add medical relationships
    if relationships and total_chars < max_graph_chars:

        graph_parts.append("\nMedical Relationships:")

        for relationship in relationships:

            source = relationship.get("source")
            target = relationship.get("target")
            relation = relationship.get("relation", "related_to")

            source_entity = next(
                (
                    e for e in entities + related_entities
                    if e.get("entity_id") == source
                ),
                {}
            )

            target_entity = next(
                (
                    e for e in entities + related_entities
                    if e.get("entity_id") == target
                ),
                {}
            )

            source_name = source_entity.get("name", source)
            target_name = target_entity.get("name", target)

            line = f"- {source_name} -> {relation} -> {target_name}"

            if total_chars + len(line) > max_graph_chars:
                break

            graph_parts.append(line)
            total_chars += len(line)

    graph_text = "\n".join(graph_parts)

    # Combine research and graph context
    augmented_context = original_context

    if graph_text:
        augmented_context += (
            "\n\n"
            "=== KNOWLEDGE GRAPH INFORMATION ===\n"
            "The following information comes from "
            "the Knowledge Graph:\n\n"
            + graph_text
        )

    # Preserve original retrieval information
    result = retrieval_context.copy()

    result["context"] = augmented_context
    result["graph_context"] = graph_text
    result["graph_entities"] = entities
    result["graph_relationships"] = relationships
    result["augmentation_applied"] = bool(graph_text)

    return result
