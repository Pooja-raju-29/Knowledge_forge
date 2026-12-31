"""Bayesian reasoning over the prerequisite graph: spreading, root cause, probes, load, calm plan."""
from knowledge_forge import belief, learning

PATH = {
    "concepts": {c: {"id": c, "name": c.title(), "description": d} for c, d in
                 [("a", "counting"), ("b", "algebra with cats"), ("c", "calculus"), ("d", "optimisation")]},
    "requires": {"b": ["a"], "c": ["b"], "d": ["c"]},
    "order": ["a", "b", "c", "d"], "fallback": False, "edited": False, "manual": [], "relations": {},
}


def fresh():
    return {"concepts": {}, "mistakes": [], "days": []}


def test_correct_answer_lifts_prerequisites_but_caps_inferred_mastery():
    d = fresh()
    for _ in range(6):
        learning.record_answer(d, "d", True, "recall")
        belief.spread(PATH, d, "d", True)
    assert belief.belief(d, "c") > belief.belief(d, "a") or belief.belief(d, "a") > learning.P_INIT
    for c in "abc":
        assert d["concepts"][c]["attempts"] == 0
        assert d["concepts"][c]["p"] <= belief.INFERRED_CAP
        assert d["concepts"][c]["p"] > learning.P_INIT


def test_nearer_prerequisites_gain_more():
    d = fresh()
    belief.spread(PATH, d, "d", True)
    assert d["concepts"]["c"]["p"] > d["concepts"]["b"]["p"] > d["concepts"]["a"]["p"]


def test_root_cause_blames_first_broken_link():
    d = fresh()
    for c in "ab":
        d["concepts"][c] = {**learning.concept_state(d, c), "p": 0.95, "attempts": 4}
    d["concepts"]["c"] = {**learning.concept_state(d, "c"), "p": 0.2, "attempts": 3}  # the gap
    causes = belief.root_cause(PATH, d, "d")
    assert causes[0]["concept"] == "c"
    assert abs(sum(x["probability"] for x in causes) - 1) < 0.02


def test_root_cause_goes_deeper_when_foundation_is_weak():
    d = fresh()
    d["concepts"]["a"] = {**learning.concept_state(d, "a"), "p": 0.05, "attempts": 3}
    for c in "bc":
        d["concepts"][c] = {**learning.concept_state(d, c), "p": 0.9, "attempts": 3}
    assert belief.root_cause(PATH, d, "d")[0]["concept"] in ("a", "d")
    assert belief.root_cause(PATH, d, "c")[0]["concept"] == "a"


def test_miss_lowers_blamed_prerequisite_more_than_innocent_one():
    d = fresh()
    d["concepts"]["a"] = {**learning.concept_state(d, "a"), "p": 0.95, "attempts": 5}
    d["concepts"]["b"] = {**learning.concept_state(d, "b"), "p": 0.5, "attempts": 2}
    before = {c: d["concepts"][c]["p"] for c in "ab"}
    belief.spread(PATH, d, "c", False)
    assert d["concepts"]["b"]["p"] < before["b"]
    assert before["a"] - d["concepts"]["a"]["p"] < before["b"] - d["concepts"]["b"]["p"]


def test_probe_prefers_uncertain_deep_concepts_and_skips_mastered():
    d = fresh()
    d["concepts"]["a"] = {**learning.concept_state(d, "a"), "p": 0.95, "attempts": 5}
    top = belief.next_probe(PATH, d, 4)
    assert "a" not in [t["concept"] for t in top]
    assert top[0]["concept"] in ("c", "d")


def test_probe_discounts_concepts_with_evidence():
    d = fresh()
    d["concepts"]["d"] = {**learning.concept_state(d, "d"), "p": 0.5, "attempts": 10}
    d["concepts"]["c"] = {**learning.concept_state(d, "c"), "p": 0.5, "attempts": 0}
    ranked = [t["concept"] for t in belief.next_probe(PATH, d, 4)]
    assert ranked.index("c") < ranked.index("d")


def test_placement_finishes_early_or_after_five_questions():
    def replay(path, knows):
        d, asked = fresh(), []
        while probe := belief.next_placement(path, d, asked):
            cid = probe["concept"]
            learning.record_answer(d, cid, cid in knows, "recall")
            belief.spread(path, d, cid, cid in knows)
            asked.append(cid)
        assert len(asked) == len(set(asked)) <= belief.PLACEMENT_QUESTIONS
        return d, asked

    short = {**PATH, "concepts": {c: PATH["concepts"][c] for c in "abc"}, "requires": {"b": ["a"], "c": ["b"]}}
    d, asked = replay(short, "")
    assert asked == ["c", "b"] and belief.belief(d, "a") < learning.P_INIT  # two misses settle what they rest on
    d, _ = replay(short, "abc")
    assert all(belief.belief(d, c) >= learning.READY for c in "abc")

    ids = [f"c{i:02}" for i in range(20)]
    long = {**PATH, "concepts": {c: {"id": c, "name": c} for c in ids},
            "requires": {c: [before] for before, c in zip(ids, ids[1:])}}
    d, asked = replay(long, ids[:10])
    assert len(asked) == belief.PLACEMENT_QUESTIONS


def test_load_filter_rises_on_misses_and_slowness_and_recovers():
    d = fresh()
    for _ in range(5):
        belief.update_load(d, True, 3000)
    assert not belief.is_overloaded(d)
    for _ in range(4):
        belief.update_load(d, False, 12000)
    assert belief.is_overloaded(d)
    for _ in range(8):
        belief.update_load(d, True, 3000)
    assert not belief.is_overloaded(d)


def test_load_filter_works_without_timing():
    d = fresh()
    for _ in range(5):
        belief.update_load(d, False)
    assert belief.load_state(d)["p"] > 0.3


def test_profile_cleans_interests():
    d = fresh()
    p = belief.set_profile(d, True, ["  trains ", "Trains", "", "x" * 100])
    assert p["calm"] and p["interests"][0] == "trains" and len(p["interests"]) == 2
    assert len(p["interests"][1]) == 40


def test_calm_plan_has_at_most_one_new_concept_and_follows_interests():
    path = {**PATH, "concepts": {**PATH["concepts"]}, "requires": {}, "order": ["a", "b", "c", "d"]}
    d = fresh()
    belief.set_profile(d, True, ["cats"])
    block = belief.calm_plan(path, d, 60)
    assert len([i for i in block if i["kind"] == "learn"]) == 1
    assert block[0]["concept"] == "b" and "interests" in block[0]["reason"]
    assert all(i["calm"] for i in block)


def test_calm_plan_shrinks_when_overloaded():
    path = {**PATH, "requires": {}}
    d = fresh()
    for c in "abc":
        d["concepts"][c] = {**learning.concept_state(d, c), "p": 0.5, "attempts": 3, "due": 1.0, "last": 1.0,
                            "interval": 1.0}
    assert len(belief.calm_plan(path, d, 60, now=10 ** 9)) == 3
    belief.load_state(d)["p"] = 0.9
    assert len(belief.calm_plan(path, d, 60, now=10 ** 9)) == 2
