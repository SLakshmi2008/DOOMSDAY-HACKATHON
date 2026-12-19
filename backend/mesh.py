
import json
import os
import random
import networkx as nx

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NODES_FILE = os.path.join(BASE_DIR, "nodes.json")


class MeshNetwork:

    def __init__(self):
        self.nodes = {}
        self.edges = []
        self.graph = nx.Graph()
        self.load_topology()

    def load_topology(self):
        with open(NODES_FILE, "r") as file:
            data = json.load(file)

        self.nodes = {
            node["id"]: node for node in data["nodes"]
        }

        self.edges = data["edges"]
        self.graph.clear()

        for node in self.nodes.values():
            self.graph.add_node(node["id"])

        for edge in self.edges:
            self.graph.add_edge(
                edge["from"],
                edge["to"],
                id=edge["id"],
                weight=self.calculate_edge_cost(edge)
            )

    def calculate_edge_cost(self, edge):
        latency = edge["latency_ms"]
        loss = edge["loss_rate"]
        return latency * (1 + loss * 10)

    def find_route(self, source, destination):
        available_graph = nx.Graph()

        for node_id, node in self.nodes.items():
            if node["online"] and not node["quarantined"]:
                available_graph.add_node(node_id)

        for edge in self.edges:
            if not edge["online"]:
                continue

            start = edge["from"]
            end = edge["to"]

            if start in available_graph and end in available_graph:
                available_graph.add_edge(
                    start,
                    end,
                    weight=self.calculate_edge_cost(edge)
                )

        try:
            return nx.shortest_path(
                available_graph,
                source=source,
                target=destination,
                weight="weight"
            )
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None

    def transmission_succeeds(self, route):
        for i in range(len(route) - 1):
            start = route[i]
            end = route[i + 1]

            edge = next(
                (
                    e for e in self.edges
                    if (
                        e["from"] == start and e["to"] == end
                    ) or (
                        e["from"] == end and e["to"] == start
                    )
                ),
                None
            )

            if edge is None or not edge["online"]:
                return False

            if random.random() < edge["loss_rate"]:
                return False

        return True

    def set_node_status(self, node_id, online):
        if node_id in self.nodes:
            self.nodes[node_id]["online"] = online
            return True
        return False

    def set_edge_status(self, edge_id, online):
        for edge in self.edges:
            if edge["id"] == edge_id:
                edge["online"] = online
                return True
        return False
