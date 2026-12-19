import json
from dataclasses import dataclass

from opo.retrieval.tune import MAX_CHARS, read_notes, training_pairs


@dataclass(frozen=True)
class Asked:
    text: str
    relevant: frozenset


def test_training_pairs_use_the_answers_the_index_holds():
    questions = {
        "formalises": [
            Asked("every prime is at least two", frozenset({"claim:a"})),
            Asked("lost", frozenset({"claim:zz"})),
        ],
        "reduces_to": [Asked("x" * (MAX_CHARS + 50), frozenset({"claim:b", "claim:c", "claim:d"}))],
    }
    texts = {"claim:a": "A", "claim:b": "B", "claim:c": "C", "claim:d": "D"}
    prompts = {"formalises": "F: ", "reduces_to": "R: "}
    pairs = training_pairs(questions, texts, prompts)
    # One pair for the first question, none for the one whose answer is missing, two of three for the last.
    assert sorted(a for _, a in pairs) == ["A", "B", "C"]
    by_answer = {a: q for q, a in pairs}
    assert by_answer["A"] == "F: every prime is at least two"
    assert by_answer["B"].startswith("R: ") and len(by_answer["B"]) == len("R: ") + MAX_CHARS
    assert training_pairs(questions, texts, prompts) == pairs  # the same order every time
    assert len(training_pairs(questions, texts, prompts, limit=2)) == 2
    assert len(training_pairs(questions, texts, prompts, per_question=3)) == 4


def test_notes_are_read_if_present(tmp_path):
    assert read_notes(tmp_path) == {}
    (tmp_path / "notes.json").write_text(json.dumps({"cutoff": "2026-12-10"}), encoding="utf-8")
    assert read_notes(tmp_path)["cutoff"] == "2026-12-10"
