import json
import os
import tempfile
from pathlib import Path

import networkx as nx


class GraphStore:
    """
    Manage medical entities and their relationships
    using a persistent NetworkX directed multigraph.
    """

    def __init__(self, storage_path=None):
        if storage_path is None:
            project_root = Path(__file__).resolve().parent.parent
            storage_path = project_root / "data" / "knowledge_graph.json"

        self.storage_path = Path(storage_path)
        self.graph = nx.MultiDiGraph()

        self.load()

    def add_entity(self, entity_id, name, entity_type, **attributes):
        """
        Add a medical entity as a graph node.
        """
        if not entity_id or not name or not entity_type:
            raise ValueError(
                "Entity ID, name and entity type are required."
            )

        self.graph.add_node(
            str(entity_id),
            name=str(name),
            entity_type=str(entity_type),
            **attributes,
        )

    def add_relationship(self, source, target, relation, **attributes):
        """
        Add a directed relationship between two entities.
        """
        if not relation or not str(relation).strip():
            raise ValueError("Relationship cannot be empty.")

        source = str(source)
        target = str(target)

        if source not in self.graph:
            raise ValueError(f"Source entity not found: {source}")

        if target not in self.graph:
            raise ValueError(f"Target entity not found: {target}")

        self.graph.add_edge(
            source,
            target,
            relation=str(relation),
            **attributes,
        )

    def get_entity(self, entity_id):
        """
        Retrieve an entity and its attributes.
        """
        entity_id = str(entity_id)

        if entity_id not in self.graph:
            return None

        return {
            "entity_id": entity_id,
            **self.graph.nodes[entity_id],
        }

    def get_relationships(self, entity_id):
        """
        Retrieve incoming, outgoing, and self-loop relationships
        associated with an entity without duplicating self-loops.
        """
        entity_id = str(entity_id)

        if entity_id not in self.graph:
            return []

        relationships = []

        for source, target, key, data in self.graph.in_edges(
            entity_id, keys=True, data=True
        ):
            if source == target:
                # Self-loops are emitted once below to avoid duplicates
                continue
            relationships.append({
                "source": source,
                "target": target,
                "direction": "incoming",
                **data,
            })

        for source, target, key, data in self.graph.out_edges(
            entity_id, keys=True, data=True
        ):
            relationships.append({
                "source": source,
                "target": target,
                "direction": "self" if source == target else "outgoing",
                **data,
            })

        return relationships

    def save(self):
        """
        Atomically persist graph nodes and relationships to JSON.
        """
        self.storage_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        graph_data = {
            "nodes": [
                {
                    "entity_id": node,
                    **attributes,
                }
                for node, attributes in self.graph.nodes(data=True)
            ],
            "edges": [
                {
                    "source": source,
                    "target": target,
                    **attributes,
                }
                for source, target, attributes
                in self.graph.edges(data=True)
            ],
        }

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.storage_path.parent,
                prefix=f".{self.storage_path.stem}_",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                json.dump(
                    graph_data,
                    tmp_file,
                    indent=2,
                    ensure_ascii=False,
                )
                tmp_file.flush()
                os.fsync(tmp_file.fileno())

            os.replace(tmp_path, self.storage_path)
        except Exception:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise

    def load(self):
        """
        Load and validate previously saved graph data from JSON.
        """
        if not self.storage_path.exists():
            return

        with self.storage_path.open(
            "r", encoding="utf-8"
        ) as file:
            graph_data = json.load(file)

        if not isinstance(graph_data, dict):
            raise ValueError("Invalid graph storage format.")

        nodes = graph_data.get("nodes", [])
        edges = graph_data.get("edges", [])

        if not isinstance(nodes, list) or not isinstance(edges, list):
            raise ValueError("Invalid nodes or edges data.")

        loaded_graph = nx.MultiDiGraph()

        for index, node in enumerate(nodes):
            if not isinstance(node, dict) or "entity_id" not in node:
                raise ValueError(
                    f"Graph node at index {index} is missing required key 'entity_id'."
                )
            node_data = node.copy()
            entity_id = str(node_data.pop("entity_id")).strip()
            if not entity_id:
                raise ValueError(
                    f"Graph node at index {index} has an empty 'entity_id'."
                )

            loaded_graph.add_node(
                entity_id,
                **node_data,
            )

        for index, edge in enumerate(edges):
            if (
                not isinstance(edge, dict)
                or "source" not in edge
                or "target" not in edge
            ):
                raise ValueError(
                    f"Graph edge at index {index} is missing required 'source' or 'target'."
                )
            edge_data = edge.copy()

            source = str(edge_data.pop("source")).strip()
            target = str(edge_data.pop("target")).strip()

            if source not in loaded_graph or target not in loaded_graph:
                raise ValueError("Graph contains an unknown entity.")

            loaded_graph.add_edge(
                source,
                target,
                **edge_data,
            )

        self.graph = loaded_graph

    def get_stats(self):
        """
        Return basic graph statistics.
        """
        return {
            "total_entities": self.graph.number_of_nodes(),
            "total_relationships": self.graph.number_of_edges(),
        }
