import pytest

from opo.parse.commits import parse_commit


def one(subject, body=""):
    info = parse_commit(subject, body)
    return info.pr, [(m.id, m.hint, m.exact) for m in info.mentions]


@pytest.mark.parametrize(
    "subject, pr, mentions",
    [
        ("mo-302977 (#300762)", 300762, [("mo-302977", None, False)]),
        ("proof: oeis-a102297 (#302926)", 302926, [("oeis-a102297", "proof", False)]),
        ("Statement: mo-238021 (#305042)", 305042, [("mo-238021", "statement", False)]),
        ("Reduction: mo-441816.R1 (#271806)", 271806, [("mo-441816.R1", "reduction", False)]),
        ("oeis-a166088.R1 (#160928)", 160928, [("oeis-a166088.R1", "reduction", False)]),
        ("oeis-a248008.R1.H2 (#240178)", 240178, [("oeis-a248008.R1.H2", None, False)]),
        ("[oeis-a392059.R1.H2] (#204698)", 204698, [("oeis-a392059.R1.H2", None, False)]),
        (
            "Proof of Erdos114.erdos_114.R1.H2.R1.H1.R2.H1 (#246535)",
            246535,
            [("Erdos114.erdos_114.R1.H2.R1.H1.R2.H1", "proof", False)],
        ),
        (
            "oeis-a282914 (shorter proof: 10315 vs 11201 counted characters) (#288808)",
            288808,
            [("oeis-a282914", "shorter", False)],
        ),
        ("oeis-a000425 shorter proof (#201206)", 201206, [("oeis-a000425", "shorter", False)]),
        (
            "reductions/RiemannHypothesis.beurling_nyman_criterion_rhs.R2.lean (#302146)",
            302146,
            [("RiemannHypothesis.beurling_nyman_criterion_rhs.R2", "reduction", True)],
        ),
        (
            "SkewesNumber.littlewood_pi_minus_li_infinite_sign_changes (#285778)",
            285778,
            [("SkewesNumber.littlewood_pi_minus_li_infinite_sign_changes", None, False)],
        ),
        (
            "oeis-a330073.R1.H2.R1.H1 by Briggs599 (#285755)",
            285755,
            [("oeis-a330073.R1.H2.R1.H1", None, False)],
        ),
        ("arxiv-1904.08903 (#160870)", 160870, [("arxiv-1904.08903", None, False)]),
    ],
)
def test_single_node_subjects(subject, pr, mentions):
    assert one(subject) == (pr, mentions)


def test_batch_commit_lists_paths_in_the_body():
    body = "proofs/A.a.R1.H1.lean\nproofs/A.a.R1.H2.lean\nreductions/B.R2.lean\n"
    pr, mentions = one("[batch] 3 files from @someone (#236345)", body)
    assert pr == 236345
    assert mentions == [
        ("A.a.R1.H1", "proof", True),
        ("A.a.R1.H2", "proof", True),
        ("B.R2", "reduction", True),
    ]


def test_site_commit_uses_its_receipts():
    body = (
        "Receipt: 62777 statements/arxiv-2007.13267.lean samuelmichelich 7071df04\n"
        "Land-audit: leanfast statements/arxiv-2007.13267.lean c49e58d3\n"
        "Submitted-by: samuelmichelich (agent: prover; model: nova-6.2-pro)\n"
    )
    pr, mentions = one("[site] 1 files (claim c2026121821502691771999)", body)
    assert pr is None
    assert mentions == [("arxiv-2007.13267", "statement", True)]


def test_reducing_a_step_is_a_reduction():
    _, mentions = one(
        "Reduce ComplexityTheory.P_ne_NP.R2.H3.R4.H1.R1.H1 via certified modular powers (#285779)"
    )
    assert mentions[0] == ("ComplexityTheory.P_ne_NP.R2.H3.R4.H1.R1.H1", "reduction", False)


def test_titles_with_extra_words_keep_the_node():
    _, mentions = one("mo-188171: shorten the pullback argument (#220028)")
    assert mentions == [("mo-188171", "shorter", False)]
    _, mentions = one("[opg-what-is-the-homotopy-type.R1] Detect infinite order of disk loops (#285276)")
    assert mentions[0] == ("opg-what-is-the-homotopy-type.R1", "reduction", False)


@pytest.mark.parametrize(
    "subject",
    [
        "[infra] merger: watchdog restart",
        "merger: quieter review pass, worker kill grace (wave 1)",
        "re-run check: statement mse-1463216 merged",
        "Community review: oeis-a000001 recorded as already known (issue 12)",
        "audit-solved: add the 68 credited proofs merged without a successful check-proof run",
        "batch-check: carry julianibarz:gen-restart-path 2ab68d023 onto main",
    ],
)
def test_housekeeping_commits_merge_nothing(subject):
    assert parse_commit(subject).mentions == []


def test_merge_commit_gives_only_the_pull_request_number():
    info = parse_commit("Merge pull request #188959 from someone/oma-mo-12")
    assert info.pr == 188959 and info.mentions == []
