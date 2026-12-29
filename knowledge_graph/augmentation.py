def augment_context(
    retrieval_context,
    graph_context,
    max_graph_chars=4000
):
    """
    Combine research context with Knowledge Graph information while
    keeping the graph section within max_graph_chars.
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

    if not isinstance(entities, list):
        entities = []
    if not isinstance(relationships, list):
        relationships = []
    if not isinstance(related_entities, list):
        related_entities = []

    graph_lines = []

    if entities:
        graph_lines.append("Matched Medical Entities:")
        for entity in entities:
            if not isinstance(entity, dict):
                continue
            name = entity.get("name", "Unknown")
            entity_type = entity.get("entity_type", "Unknown")
            graph_lines.append(f"- {name} (Type: {entity_type})")

    if relationships:
        relationship_lines = []
        all_entities = entities + related_entities

        for relationship in relationships:
            if not isinstance(relationship, dict):
                continue

            source = relationship.get("source")
            target = relationship.get("target")
            relation = relationship.get("relation", "related_to")

            source_entity = next(
                (item for item in all_entities
                 if isinstance(item, dict) and item.get("entity_id") == source),
                {}
            )
            target_entity = next(
                (item for item in all_entities
                 if isinstance(item, dict) and item.get("entity_id") == target),
                {}
            )

            source_name = source_entity.get("name", source)
            target_name = target_entity.get("name", target)
            relationship_lines.append(
                f"- {source_name} -> {relation} -> {target_name}"
            )

        if relationship_lines:
            graph_lines.append("Medical Relationships:")
            graph_lines.extend(relationship_lines)

    # Count every character in the graph section, including headings/newlines.
    graph_text = ""
    for line in graph_lines:
        candidate = line if not graph_text else graph_text + "\n" + line
        if len(candidate) > max_graph_chars:
            break
        graph_text = candidate

    augmented_context = original_context
    if graph_text:
        section_header = (
            "\n\n=== KNOWLEDGE GRAPH INFORMATION ===\n"
            "The following information comes from the Knowledge Graph:\n\n"
        )
        augmented_context += section_header + graph_text

    result = retrieval_context.copy()
    result["context"] = augmented_context
    result["graph_context"] = graph_text
    result["graph_entities"] = entities
    result["graph_relationships"] = relationships
    result["augmentation_applied"] = bool(graph_text)

    return result
