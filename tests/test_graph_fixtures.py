"""QZ-14 structural checks. The reference answers are written by hand."""

import json
from pathlib import Path

import networkx as nx
import pytest

ROOT = Path(__file__).parent / "fixtures" / "graphs"


def read(name):
    return json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8"))


EXPECTED = read("expected")


def graph(name):
    data = read(name)
    nodes = data["nodes"]
    assert data["directed"] is True
    assert data["source"] == "A" and "A" in nodes
    assert all(isinstance(node, str) and node for node in nodes)
    assert len(nodes) == len(set(nodes))
    # NetworkX would silently create undeclared endpoints.
    for index, (sender, recipient) in enumerate(data["edges"]):
        for node in (sender, recipient):
            if node not in nodes:
                raise ValueError(f"{name}: edge {index} references unknown node {node}")
    g = nx.DiGraph()
    g.add_nodes_from(nodes)
    g.add_edges_from(data["edges"])
    assert g.number_of_edges() == len(data["edges"])
    return g


@pytest.mark.parametrize("name", EXPECTED)
def test_manual_routes(name):
    g = graph(name)
    expected = EXPECTED[name]
    assert {n: sorted(g.successors(n)) for n in g} == expected["outgoing"]
    reached = nx.descendants(g, "A")
    assert sorted(reached) == expected["reachable"]
    assert sorted(set(g) - reached - {"A"}) == expected["unreachable"]
    assert sum(g.out_degree(n) for n in reached | {"A"}) == expected["deliveries"]


def test_reversed_arc_changes_routes_without_changing_size():
    g = graph("chain")
    assert nx.descendants(g, "C") == set()
    g.remove_edge("B", "C")
    g.add_edge("C", "B")
    assert nx.descendants(g, "A") == nx.descendants(g, "C") == {"B"}


def test_diamond_keeps_both_senders():
    assert set(graph("diamond").predecessors("D")) == {"B", "C"}


def test_cycle_returns_to_source_without_counting_it_again():
    g = graph("cycle")
    assert set(g.predecessors("A")) == {"C"}
    assert nx.descendants(g, "A") == {"B", "C"}


def test_isolated_node_survives_loading():
    assert set(nx.isolates(graph("isolate"))) == {"C"}


def test_cut_bridge_disconnects_second_community():
    g = graph("bridge")
    groups = read("bridge")["communities"]
    assert groups == {"A": "left", "B": "left", "C": "right", "D": "right"}
    assert [(u, v) for u, v in g.edges if groups[u] != groups[v]] == [("B", "C")]
    g.remove_edge("B", "C")
    assert set(g) - {"A"} - nx.descendants(g, "A") == {"C", "D"}


def test_string_ids_are_distinct():
    assert nx.shortest_path(graph("string_ids"), "A", "1") == ["A", "01", "1"]


def test_unknown_endpoint_rejected_before_graph_construction():
    with pytest.raises(ValueError, match="edge 1 references unknown node X"):
        graph("invalid/unknown_endpoint")
