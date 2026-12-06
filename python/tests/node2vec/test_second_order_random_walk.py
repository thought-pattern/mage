"""Tests for test second order random walk."""

from numpy import all as np_all, array as np_array, isclose as np_isclose
from pytest import mark as pytest_mark

from mage.node2vec import second_order_random_walk as second_order_random_walk_module
from mage.node2vec.graph import GraphHolder
from mage.node2vec.second_order_random_walk import SecondOrderRandomWalk

P = 2
Q = 0.5
WALK_LENGTH = 4
NUM_WALKS = 3
EDGES_WEIGHTS_DICT = {
    (0, 1): 1.5,
    (0, 2): 3,
    (0, 4): 4.1,
    (1, 5): 1.7,
    (1, 6): 2.6,
    (2, 5): 1.8,
    (3, 0): 1.9,
    (4, 6): 10,
    (7, 1): 21,
    (7, 5): 21,
    (7, 6): 13,
    (0, 5): 14,
    (6, 0): 17,
}


def normalize(array: list[float]):
    computed_return_value = np_array(array) / sum(array)
    return computed_return_value


UNDIRECT_GRAPH_EDGE_TRANSITION_PROBS = {
    (0, 1): normalize(
        [
            EDGES_WEIGHTS_DICT.get((0, 1), 0.0) * 1 / P,
            EDGES_WEIGHTS_DICT.get((1, 5), 0.0) * 1,
            EDGES_WEIGHTS_DICT.get((1, 6), 0.0) * 1,
            EDGES_WEIGHTS_DICT.get((7, 1), 0.0) * 1 / Q,
        ]
    ),
    (3, 0): normalize(
        [
            EDGES_WEIGHTS_DICT.get((0, 1), 0.0) * 1 / Q,
            EDGES_WEIGHTS_DICT.get((0, 2), 0.0) * 1 / Q,
            EDGES_WEIGHTS_DICT.get((3, 0), 0.0) * 1 / P,
            EDGES_WEIGHTS_DICT.get((0, 4), 0.0) * 1 / Q,
            EDGES_WEIGHTS_DICT.get((0, 5), 0.0) * 1 / Q,
            EDGES_WEIGHTS_DICT.get((6, 0), 0.0) * 1 / Q,
        ]
    ),
}

DIRECT_GRAPH_EDGE_TRANSITION_PROBS = {
    (0, 1): normalize(
        [
            EDGES_WEIGHTS_DICT.get((1, 5), 0.0) * 1 / Q,
            EDGES_WEIGHTS_DICT.get((1, 6), 0.0) * 1,
        ]
    ),
    (3, 0): normalize(
        [
            EDGES_WEIGHTS_DICT.get((0, 1), 0.0) * 1 / Q,
            EDGES_WEIGHTS_DICT.get((0, 2), 0.0) * 1 / Q,
            EDGES_WEIGHTS_DICT.get((0, 4), 0.0) * 1 / Q,
            EDGES_WEIGHTS_DICT.get((0, 5), 0.0) * 1 / Q,
        ]
    ),
}

UNDIRECT_GRAPH_FIRST_PASS_TRANSITION_PROBS = {
    1: normalize(
        [
            EDGES_WEIGHTS_DICT.get((0, 1), 0.0),
            EDGES_WEIGHTS_DICT.get((1, 5), 0.0),
            EDGES_WEIGHTS_DICT.get((1, 6), 0.0),
            EDGES_WEIGHTS_DICT.get((7, 1), 0.0),
        ]
    ),
    0: normalize(
        [
            EDGES_WEIGHTS_DICT.get((0, 1), 0.0),
            EDGES_WEIGHTS_DICT.get((0, 2), 0.0),
            EDGES_WEIGHTS_DICT.get((3, 0), 0.0),
            EDGES_WEIGHTS_DICT.get((0, 4), 0.0),
            EDGES_WEIGHTS_DICT.get((0, 5), 0.0),
            EDGES_WEIGHTS_DICT.get((6, 0), 0.0),
        ]
    ),
}

DIRECT_GRAPH_FIRST_PASS_TRANSITION_PROBS = {
    1: normalize([EDGES_WEIGHTS_DICT.get((1, 5), 0.0), EDGES_WEIGHTS_DICT.get((1, 6), 0.0)]),
    0: normalize(
        [
            EDGES_WEIGHTS_DICT.get((0, 1), 0.0),
            EDGES_WEIGHTS_DICT.get((0, 2), 0.0),
            EDGES_WEIGHTS_DICT.get((0, 4), 0.0),
            EDGES_WEIGHTS_DICT.get((0, 5), 0.0),
        ]
    ),
}


def get_transition_probs(is_directed):
    if is_directed:
        return DIRECT_GRAPH_EDGE_TRANSITION_PROBS
    return UNDIRECT_GRAPH_EDGE_TRANSITION_PROBS


def get_first_pass_transition_probs(is_directed):
    if is_directed:
        return DIRECT_GRAPH_FIRST_PASS_TRANSITION_PROBS
    return UNDIRECT_GRAPH_FIRST_PASS_TRANSITION_PROBS


def same_array_values(array_1: object, array_2: object, absolute_tolerance=1e-5) -> bool:
    computed_return_value = np_all(
        np_isclose(
            np_array(array_1),
            np_array(array_2),
            atol=absolute_tolerance,
        )
    )
    boolean_result = bool(computed_return_value)
    return boolean_result


@pytest_mark.parametrize(
    "dataset, is_directed",
    [
        (EDGES_WEIGHTS_DICT, True),
        (EDGES_WEIGHTS_DICT, False),
    ],
)
def test_graph_transition_probs(dataset, is_directed):
    basic_graph = GraphHolder(dataset, is_directed)

    graph_transition_probs = get_transition_probs(is_directed)

    second_order_random_walk = SecondOrderRandomWalk(p=P, q=Q, walk_length=WALK_LENGTH, num_walks=NUM_WALKS)
    second_order_random_walk.set_graph_transition_probs(basic_graph)

    for edge, correct_transition_probs in graph_transition_probs.items():
        calculated_transition_probs = basic_graph.get_edge_transition_probs(edge)
        assert same_array_values(calculated_transition_probs, correct_transition_probs)


@pytest_mark.parametrize(
    "dataset, is_directed",
    [
        (EDGES_WEIGHTS_DICT, True),
        (EDGES_WEIGHTS_DICT, False),
    ],
)
def test_graph_first_pass_transition_probs(dataset, is_directed):
    basic_graph = GraphHolder(dataset, is_directed)

    graph_transition_probs = get_first_pass_transition_probs(is_directed)

    second_order_random_walk = SecondOrderRandomWalk(p=P, q=Q, walk_length=WALK_LENGTH, num_walks=NUM_WALKS)
    second_order_random_walk.set_first_pass_transition_probs(basic_graph)

    for node, correct_transition_probs in graph_transition_probs.items():
        calculated_transition_probs = basic_graph.get_node_first_pass_transition_probs(node)
        assert same_array_values(calculated_transition_probs, correct_transition_probs)


@pytest_mark.parametrize(
    "dataset, is_directed",
    [
        (EDGES_WEIGHTS_DICT, True),
        (EDGES_WEIGHTS_DICT, False),
    ],
)
def test_second_order_walks(dataset, is_directed, monkeypatch):
    basic_graph = GraphHolder(dataset, is_directed)
    second_order_random_walk = SecondOrderRandomWalk(p=P, q=Q, walk_length=WALK_LENGTH, num_walks=NUM_WALKS)

    recorded_draws = []
    original_choice = second_order_random_walk_module.np_random.choice

    def recording_choice(a, *args, p=None, **kwargs):
        recorded_draws.append((list(a), list(p) if p is not None else []))
        return original_choice(a, *args, p=p, **kwargs)

    monkeypatch.setattr(second_order_random_walk_module.np_random, "choice", recording_choice)
    walks = second_order_random_walk.sample_node_walks(basic_graph)

    assert len(walks) == second_order_random_walk.num_walks * len(basic_graph.nodes)

    draw_index = 0
    second_order_steps = 0
    for walk in walks:
        for i in range(1, len(walk)):
            assert basic_graph.has_edge(walk[i - 1], walk[i])
            neighbors, probs = recorded_draws[draw_index]
            draw_index += 1
            assert neighbors == basic_graph.get_neighbors(walk[i - 1])
            if i == 1:
                assert same_array_values(probs, basic_graph.get_node_first_pass_transition_probs(walk[0]))
            else:
                second_order_steps += 1
                assert same_array_values(probs, basic_graph.get_edge_transition_probs((walk[i - 2], walk[i - 1])))

    assert draw_index == len(recorded_draws)
    assert second_order_steps > 0
