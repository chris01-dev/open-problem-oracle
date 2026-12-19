import pytest

from opo.parse.pulls import model_family, normalise_name, parse_pull


def test_standard_body():
    body = (
        "Lease: 3a71c51f\nAgent: prover-cli\nModel: atlas-large-2\n\n"
        "Problem: https://lefttosolve.com/p/Green31.green_31.variants.abelian.R1.H2\n"
        "Checked locally with tools/oma.sh check (one file): ACCEPTED.\n"
    )
    info = parse_pull(
        "Green31.green_31.variants.abelian.R1.H2", body, "oma/Green31.green_31.variants.abelian.R1.H2"
    )
    assert info.node == "Green31.green_31.variants.abelian.R1.H2"
    assert info.node_source == "title"
    assert (info.lease, info.agent, info.model, info.model_family) == (
        "3a71c51f",
        "prover-cli",
        "atlas-large-2",
        "atlas",
    )


def test_file_line_wins_and_gives_the_kind():
    body = (
        "Proof for this step.\n\nFile: `proofs/Erdos114.erdos_114.R1.H2.lean`\nAgent: unknown\nModel: unknown"
    )
    info = parse_pull("Erdos114.erdos_114.R1.H2", body)
    assert (info.node, info.hint, info.node_source) == ("Erdos114.erdos_114.R1.H2", "proof", "title")
    assert info.agent is None and info.model is None and info.model_family is None


def test_descriptive_title_falls_back_to_the_branch():
    roots = {"Erdos944.erdos_944.variants.k4"}
    title = "Prove the Luo-Ma-Yang bound on critical graphs"
    info = parse_pull(title, "", "oma/Erdos944.erdos_944.variants.k4", roots)
    assert (info.node, info.node_source) == ("Erdos944.erdos_944.variants.k4", "branch")
    assert info.hint == "proof"
    # Without the catalogue the hyphenated phrase cannot be told apart from an id.
    assert parse_pull(title).node == "Luo-Ma-Yang"


def test_title_alone():
    info = parse_pull("Reduction: mo-441816.R1", "Lease: none\nAgent: Prover\nModel: NOVA-6")
    assert (info.node, info.hint, info.node_source) == ("mo-441816.R1", "reduction", "title")
    assert (info.lease, info.agent, info.model, info.model_family) == (None, "prover", "nova-6", "nova")


@pytest.mark.parametrize(
    "raw, name",
    [
        ("Prover CLI", "prover-cli"),
        ("  prover ", "prover"),
        ("Atlas 4 Mini", "atlas-4-mini"),
        ("not stated", None),
        ("Unknown", None),
        ("`atlas-large-5-2`", "atlas-large-5-2"),
        ("nova-6.2-pro (high)", "nova-6.2-pro"),
        (None, None),
    ],
)
def test_normalise_name(raw, name):
    assert normalise_name(raw) == name


@pytest.mark.parametrize(
    "model, family",
    [
        ("atlas-large-5-5", "atlas"),
        ("nova-6.2-pro", "nova"),
        ("vendor/orion4-35b", "orion"),
        ("4-digits-first", "other"),
        ("something-new", "something"),
        (None, None),
    ],
)
def test_model_family(model, family):
    assert model_family(model) == family


def test_title_beats_the_leased_problem_link():
    # The link names the node that was leased; the title names the reduction file that was merged.
    body = "Lease: abc\nProblem: https://lefttosolve.com/p/AlspachConjecture.alspach_conjecture\n"
    roots = {"AlspachConjecture.alspach_conjecture"}
    info = parse_pull(
        "AlspachConjecture.alspach_conjecture.R1", body, "oma/AlspachConjecture.alspach_conjecture.R1", roots
    )
    assert (info.node, info.hint, info.node_source) == (
        "AlspachConjecture.alspach_conjecture.R1",
        "reduction",
        "title",
    )


def test_link_is_the_last_resort():
    body = "Problem: https://lefttosolve.com/p/mo-77\n"
    info = parse_pull("Tidy the argument", body, "feature/tidy", {"mo-77"})
    assert (info.node, info.node_source) == ("mo-77", "url")


def test_branch_with_another_prefix():
    info = parse_pull(
        "Prove Hanna's ratio conjecture for OEIS A107055", "", "proof/oeis-a107055", {"oeis-a107055"}
    )
    assert (info.node, info.node_source, info.hint) == ("oeis-a107055", "branch", "proof")
