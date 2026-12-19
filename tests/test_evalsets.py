from datetime import UTC, datetime

from opo.models.embedder import HashEmbedder
from opo.retrieval.chunks import build_chunks
from opo.retrieval.evalsets import formalises, reduces_to, run, split
from opo.retrieval.index import ChunkIndex
from opo.retrieval.search import Searcher


def test_formalises_questions(world):
    world.con.execute(
        "UPDATE problems SET statement = repeat('Do the partial sums always grow? ', 3) WHERE id = 'mo-1'"
    )
    (q,) = formalises(world)
    assert q.id == "formalises:mo-1" and q.relation == "formalises"
    assert q.relevant == {"claim:mo-1"} and q.group == "mo-1"
    assert q.at.strftime("%m-%d %H") == "12-01 09"


def test_reduces_to_questions(world):
    (q,) = reduces_to(world)
    assert q.id == "reduces_to:A.a"
    assert q.relevant == {"claim:A.a.R1.H1", "claim:A.a.R1.H2"}
    assert q.exclude == ("claim:A.a",)
    assert q.at.strftime("%m-%d %H") == "12-02 09"
    assert q.text == "theorem a : ∀ n, P n"


def test_split_is_forward_in_time(world):
    questions = reduces_to(world)
    early, late = split(questions, datetime(2026, 12, 2, tzinfo=UTC))
    assert (len(early), len(late)) == (0, 1)
    early, late = split(questions, datetime(2026, 12, 3, tzinfo=UTC))
    assert (len(early), len(late)) == (1, 0)


def test_run_scores_a_search(world, tmp_path):
    embedder = HashEmbedder(128)
    index = ChunkIndex(tmp_path / "index", embedder)
    index.sync(build_chunks(world))
    result = run(Searcher(index, embedder), reduces_to(world), depth=10)
    assert result.relation == "reduces_to" and len(result.rankings) == 1
    assert "claim:A.a" not in result.rankings[0]
    scores = result.scores(samples=50)
    assert scores["recall@10"].value == 1.0
    assert result.seconds_per_query > 0
