from app.worker.matching import assign_greedy, item_costs


def test_my_thermos_beats_other_thermos():
    mine = [1.0, 0.0, 0.0]
    dets = {10: [0.1, 1.0, 0.0], 11: [0.95, 0.05, 0.0]}  # 11 benim termosuma benziyor
    costs = item_costs(dets, {1: [mine]})
    assert assign_greedy(costs, max_cost=0.35) == {1: 11}


def test_threshold_blocks_weak_match():
    costs = item_costs({10: [0.0, 1.0]}, {1: [[1.0, 0.0]]})
    assert assign_greedy(costs, max_cost=0.35) == {}
