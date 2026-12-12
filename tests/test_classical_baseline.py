import networkx as nx
import numpy as np
import pytest

import main
import main_new


def run_simulation(implementation, seed=42):
    graph = nx.watts_strogatz_graph(100, 4, 0.1, seed=123)
    graph.add_node(100)  # Include an isolated agent.
    rule = implementation.SwitchingRule(spontaneous=0.03, social=1.0, environmental=0.4)

    def external_field(time, node_id):
        return 0.7 if time < 1.0 else -0.7

    network = implementation.SocialNetwork(
        graph=graph,
        rule=rule,
        external_field=external_field,
        seed=seed,
    )
    return implementation.Simulator(network).run(steps=40, dt=0.05)


@pytest.mark.parametrize("implementation", [main, main_new])
def test_simulation_invariants(implementation):
    result = run_simulation(implementation)
    assert result.states.shape == (41, 101)
    assert result.switches.shape == (40,)
    assert np.isin(result.states, [-1, 1]).all()
    np.testing.assert_allclose(result.times, np.arange(41) * 0.05)
    np.testing.assert_array_equal(
        result.switches, np.count_nonzero(np.diff(result.states, axis=0), axis=1)
    )
    np.testing.assert_allclose(result.magnetization, result.states.mean(axis=1))
    np.testing.assert_allclose(result.plus_fraction, (result.states == 1).mean(axis=1))


@pytest.mark.parametrize("implementation", [main, main_new])
def test_same_seed_reproduces_trajectory(implementation):
    first = run_simulation(implementation)
    second = run_simulation(implementation)
    assert first.nodes == second.nodes
    np.testing.assert_array_equal(first.states, second.states)
    np.testing.assert_array_equal(first.times, second.times)
    np.testing.assert_array_equal(first.switches, second.switches)


def test_original_and_modular_implementations_agree():
    original = run_simulation(main)
    modular = run_simulation(main_new)
    assert original.nodes == modular.nodes
    np.testing.assert_array_equal(original.states, modular.states)
    np.testing.assert_array_equal(original.times, modular.times)
    np.testing.assert_array_equal(original.switches, modular.switches)


@pytest.mark.parametrize("implementation", [main, main_new])
def test_zero_rates_preserve_state(implementation):
    network = implementation.SocialNetwork(
        graph=nx.empty_graph(2),
        rule=implementation.SwitchingRule(spontaneous=0, social=0, environmental=0),
        external_field=lambda time, node: 0.0,
        seed=42,
    )
    initial = network.states().copy()
    assert network.step(1.0) == 0
    np.testing.assert_array_equal(network.states(), initial)


@pytest.mark.parametrize("implementation", [main, main_new])
def test_switching_rate(implementation):
    rule = implementation.SwitchingRule(spontaneous=0.1, social=0.6, environmental=0.2)
    assert rule.rate(1, [-1], -1.0) == pytest.approx(0.9)
    assert rule.rate(1, [], -1.0) == pytest.approx(0.3)
    with pytest.raises(ValueError):
        rule.rate(1, [], 1.1)
    with pytest.raises(ValueError):
        implementation.SwitchingRule(spontaneous=-1)
