"""The retrieval relations the system knows, each with the instruction given to the models.

A relation says what makes a document relevant to a query. Surface similarity is only one of them; most of
what matters here is whether a document would be used in settling the query.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Relation:
    name: str
    instruction: str
    describes: str


RELATIONS: dict[str, Relation] = {
    r.name: r
    for r in (
        Relation(
            "formalises",
            "Given an informal mathematical statement, retrieve the Lean 4 formal statement "
            "that expresses it",
            "informal statement -> its formal statement",
        ),
        Relation(
            "reduces_to",
            "Given a mathematical statement, retrieve the intermediate hypotheses or lemmas "
            "that a proof of it would be reduced to",
            "statement -> hypotheses of its reductions",
        ),
        Relation(
            "uses_lemma",
            "Given a mathematical statement, retrieve library lemmas and definitions "
            "that a proof of it would use",
            "statement -> library declarations cited by its accepted proof",
        ),
        Relation(
            "same_methods",
            "Given a mathematical problem, retrieve other problems that would be settled by the same methods",
            "problem -> problems with a similar fate for similar reasons",
        ),
        Relation(
            "same_flaw",
            "Given a formal statement of a problem, retrieve formal statements that fail to capture their "
            "problem in the same way",
            "statement -> statements flagged for the same reason",
        ),
    )
}


def instruction(relation: str) -> str:
    return RELATIONS[relation].instruction
