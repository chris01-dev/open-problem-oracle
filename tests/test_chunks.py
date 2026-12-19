from opo.retrieval.chunks import build_chunks, tokenize
from opo.store.derive import derive


def test_tokenize_splits_identifiers():
    tokens = tokenize("theorem t : Nat.Prime.two_le n ∧ isUnitaryPerfect n ≤ 2")
    for expected in (
        "nat",
        "prime",
        "two_le",
        "two",
        "le",
        "isunitaryperfect",
        "unitary",
        "perfect",
        "∧",
        "≤",
        "2",
    ):
        assert expected in tokens


def test_chunks_of_the_small_world(world):
    world.insert("library", [{"name": "Nat.Even.pos", "kind": "theorem", "module": "Lib.Nat"}], replace=True)
    derive(world)
    chunks = {c.id: c for c in build_chunks(world)}
    assert set(chunks) == {
        "problem:A.a",
        "problem:mo-1",
        "problem:mo-2",
        "claim:A.a",
        "claim:mo-1",
        "claim:A.a.R1.H1",
        "claim:A.a.R1.H2",
        "strategy:A.a.R1",
        "proof:A.a.R1.H1",
        "proof:mo-1",
        "review:maintainer:flagged:mo-1",
    }
    claim = chunks["claim:mo-1"]
    # The definition the claim depends on travels with it, and so does the author's one-line description.
    assert "def s (n : ℕ) : ℕ := n * (n + 1) / 2" in claim.text
    assert claim.text.startswith("The sums grow.")
    assert claim.text.endswith("∀ n : ℕ, s n ≤ s (n + 1)")
    step = chunks["claim:A.a.R1.H2"]
    assert step.text == "The odd case.\nHypothesis 2 in a reduction of A.a\n∀ n : ℕ, Odd n → P n"
    assert (step.node, step.root, step.meta) == ("A.a.R1.H2", "A.a", {"node_kind": "step", "depth": 1})
    strategy = chunks["strategy:A.a.R1"]
    assert strategy.node == "A.a"
    assert strategy.text == "Split by parity.\n\nCredit: @bob\nH1: The even case.\nH2: The odd case."
    assert "Nat.Even.pos" in chunks["proof:mo-1"].text


def test_chunks_carry_the_moment_they_became_true(world):
    world.insert("library", [{"name": "Nat.Even.pos", "kind": "theorem", "module": "Lib.Nat"}], replace=True)
    derive(world)
    when = {c.id: c.valid_from.strftime("%m-%d %H") if c.valid_from else None for c in build_chunks(world)}
    assert when["claim:mo-1"] == "12-01 09"
    assert when["claim:A.a.R1.H1"] == "12-02 09"
    assert when["strategy:A.a.R1"] == "12-02 09"
    assert when["proof:mo-1"] == "12-05 09"
    # Dated the 6th, so known from the start of the 7th.
    assert when["review:maintainer:flagged:mo-1"] == "12-07 00"
    # A problem with no dated start can never be shown in the past.
    assert when["problem:mo-2"] is None


def test_rows_are_stable(world):
    a = {c.id: c.row() for c in build_chunks(world)}
    b = {c.id: c.row() for c in build_chunks(world)}
    assert a == b
    row = a["claim:A.a.R1.H1"]
    assert len(row["digest"]) == 40 and "even" in row["tokens"].split()
