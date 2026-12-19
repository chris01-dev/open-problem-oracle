import pytest

from opo.parse.ids import ancestors, parse, root_of


@pytest.mark.parametrize(
    "node_id, kind, root, parent, depth",
    [
        ("mo-431806", "problem", "mo-431806", None, 0),
        ("Erdos1082.erdos_1082.parts.i", "problem", "Erdos1082.erdos_1082.parts.i", None, 0),
        ("arxiv-2007.13267", "problem", "arxiv-2007.13267", None, 0),
        ("mo-506281.R1", "reduction", "mo-506281", "mo-506281", 1),
        ("oeis-a248008.R1.H2", "step", "oeis-a248008", "oeis-a248008.R1", 1),
        ("Erdos69.erdos_69.R1.H1.R1", "reduction", "Erdos69.erdos_69", "Erdos69.erdos_69.R1.H1", 2),
        ("Erdos69.erdos_69.R1.H1.R1.H4", "step", "Erdos69.erdos_69", "Erdos69.erdos_69.R1.H1.R1", 2),
        (
            "Arxiv.2607.06396.alon.R1.H2.R12.H10",
            "step",
            "Arxiv.2607.06396.alon",
            "Arxiv.2607.06396.alon.R1.H2.R12",
            2,
        ),
    ],
)
def test_parse(node_id, kind, root, parent, depth):
    n = parse(node_id)
    assert (n.kind, n.root, n.parent, n.depth) == (kind, root, parent, depth)
    assert root_of(node_id) == root


def test_indices_and_target():
    n = parse("Erdos69.erdos_69.R2.H3")
    assert (n.reduction_index, n.hypothesis_index) == (2, 3)
    assert n.target == "Erdos69.erdos_69"
    assert parse("Erdos69.erdos_69.R2").target is None
    assert parse("Erdos69.erdos_69.R1.H1.R3.H2").target == "Erdos69.erdos_69.R1.H1"


def test_names_that_only_look_like_suffixes():
    # A capital R or H inside a name is not a reduction marker.
    assert parse("Graph.RH12.thing").kind == "problem"
    assert parse("X.R1x").kind == "problem"
    assert parse("X.H2").kind == "problem"


def test_ancestors():
    assert ancestors("A.b.R1.H2.R3.H1") == ["A.b.R1.H2", "A.b"]
    assert ancestors("A.b.R1") == ["A.b"]
    assert ancestors("A.b") == []


def test_catalogue_decides_where_the_root_ends():
    roots = {"Erdos503.erdos_503.variants.R2", "Erdos503.erdos_503", "mo-1"}
    n = parse("Erdos503.erdos_503.variants.R2", roots)
    assert (n.kind, n.root, n.parent) == ("problem", "Erdos503.erdos_503.variants.R2", None)
    n = parse("Erdos503.erdos_503.variants.R2.R1.H2", roots)
    assert (n.kind, n.root, n.depth) == ("step", "Erdos503.erdos_503.variants.R2", 1)
    assert n.parent == "Erdos503.erdos_503.variants.R2.R1"
    assert root_of("mo-1.R2.H1.R1", roots) == "mo-1"
    # Unknown roots still parse by shape.
    assert parse("gone-7.R1.H1", roots).root == "gone-7"
