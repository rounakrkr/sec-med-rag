import json
import logging
import re
from pathlib import Path

from knowledge_graph.graph_store import GraphStore

logger = logging.getLogger(__name__)

_DEFAULT_STORAGE_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "knowledge_graph.json"
)
_GRAPH_CACHE: dict[Path, tuple[tuple[int, int] | None, GraphStore]] = {}


def clear_graph_cache() -> None:
    """Clear the cached GraphStore instances (useful in tests)."""
    _GRAPH_CACHE.clear()


def _get_cached_graph_store(storage_path: Path | None = None) -> GraphStore | None:
    """
    Load and cache GraphStore by file mtime/size so repeated requests avoid
    re-parsing knowledge_graph.json on disk. Degrades gracefully if the
    persisted graph file is corrupted or unreadable.
    """
    target_path = Path(storage_path or _DEFAULT_STORAGE_PATH).resolve()

    try:
        if target_path.exists():
            stat = target_path.stat()
            signature: tuple[int, int] | None = (stat.st_mtime_ns, stat.st_size)
        else:
            signature = None
    except OSError as exc:
        logger.warning("Unable to stat knowledge graph file %s: %s", target_path, exc)
        return None

    cached = _GRAPH_CACHE.get(target_path)
    if cached is not None and cached[0] == signature:
        return cached[1]

    try:
        store = GraphStore(storage_path=target_path)
    except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
        logger.warning(
            "Failed to load knowledge graph from %s (%s); continuing without KG context.",
            target_path,
            exc,
        )
        return None

    _GRAPH_CACHE[target_path] = (signature, store)
    return store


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
    max_relationships=10,
):
    """
    Retrieve entities matching query words and their connected relationships,
    ranking full phrase matches above partial token overlaps.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    if not isinstance(max_entities, int) or isinstance(max_entities, bool) or max_entities <= 0:
        raise ValueError("max_entities must be positive.")

    if not isinstance(max_relationships, int) or isinstance(max_relationships, bool) or max_relationships <= 0:
        raise ValueError("max_relationships must be positive.")

    if graph_store is None:
        graph_store = _get_cached_graph_store()
        if graph_store is None:
            return {
                "query": query,
                "matched_entities": [],
                "relationships": [],
                "related_entities": [],
                "total_entities": 0,
                "total_relationships": 0,
            }

    graph = graph_store.graph
    query_tokens = _normalize_tokens(query)
    query_words = set(query_tokens)

    scored_entities = []
    for entity_id, attributes in graph.nodes(data=True):
        name = str(attributes.get("name", ""))
        entity_tokens = _normalize_tokens(name)
        entity_words = set(entity_tokens)

        if not entity_tokens:
            continue

        is_phrase = _contains_phrase(query_tokens, entity_tokens)
        overlap_count = len(query_words.intersection(entity_words))

        if not is_phrase and overlap_count == 0:
            continue

        overlap_ratio = overlap_count / len(entity_words)
        # Full phrase matches strictly outrank partial token overlaps;
        # longer/more specific phrases rank first, with deterministic tie-breaks.
        rank_key = (
            1 if is_phrase else 0,
            len(entity_tokens) if is_phrase else overlap_count,
            overlap_ratio,
            -len(entity_tokens),
            name.lower(),
        )
        scored_entities.append((
            rank_key,
            {
                "entity_id": entity_id,
                **attributes,
            },
        ))

    scored_entities.sort(
        key=lambda item: (
            -item[0][0],
            -item[0][1],
            -item[0][2],
            -item[0][3],
            item[0][4],
        )
    )
    matched_entities = [entity for _, entity in scored_entities[:max_entities]]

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
        "total_relationships": len(relationships),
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
