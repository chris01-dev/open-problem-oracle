from opo.parse.lean import outline, segments

STATEMENT = """import Mathlib

/-!
# A000001: conjectures on the number of groups of order n

Source: https://oeis.org/A000001
Credit: @someone-1
-/

namespace OMA.S_oeis_a000001

/-- Two group structures on `Fin n` are isomorphic. -/
def IsoRel (n : ℕ) (G H : Group (Fin n)) : Prop :=
  Nonempty (@MulEquiv (Fin n) (Fin n) (letI := G; inferInstance) (letI := H; inferInstance))

/-- `gnu n`: the number of groups of order `n`. -/
noncomputable def gnu (n : ℕ) : ℕ := Nat.card (Quot (IsoRel n))

/-- Conjectures 1 and 2. -/
theorem main : (∀ n : ℕ, 1 ≤ n → ∃ k : ℕ, gnu^[k] n = 1) ∧
    (∀ i j : ℕ, gnu i * gnu j ≤ gnu (i * j)) := by
  sorry

end OMA.S_oeis_a000001
"""

REDUCTION = """import OMAReductions.R_Erdos1052_erdos_1052_R1_H2_R4

/-! Group simple odd prime factors by the valuation of p + 1.

Credit: @bennybuoy
-/
namespace OMA.R_Erdos1052_erdos_1052_R1_H2_R4_H1_R1

open scoped BigOperators

/-- For each fixed valuation of p + 1, bound the number of simple odd primes. -/
def H1 : Prop :=
  ∀ k : ℕ, ∃ C : ℕ, ∀ n : ℕ, Erdos1052.IsUnitaryPerfect n →
    ((n.primeFactors.filter (fun p => p ≠ 2)).filter
      (fun p => (1 + p).factorization 2 = k)).card ≤ C

-- Some fixed power of two excludes the residue class of minus one.
-- (second line of the note)
private def H2 : Prop :=
  ∃ d : ℕ, ∀ n : ℕ, let m := n + 1; ¬ 2 ^ d ∣ m

theorem main : H1 → H2 → OMA.R_Erdos1052_erdos_1052_R1_H2_R4.H1 := by
  intro hcount ⟨d, hexclude⟩
  have h := Nat.Prime.two_le -- not Fake.name_in_comment
  exact Finset.sum_le_sum (by simp) |>.trans (by omega)

end OMA.R_Erdos1052_erdos_1052_R1_H2_R4_H1_R1
"""


def test_segments_handle_nested_comments_and_strings():
    src = 'def a := "x -- not a comment" /- outer /- inner -/ still -/ -- tail\ndef b := 1\n'
    kinds = [(s.kind, s.text) for s in segments(src) if s.kind != "code"]
    assert kinds == [
        ("string", '"x -- not a comment"'),
        ("block", "/- outer /- inner -/ still -/"),
        ("line", "-- tail"),
    ]


def test_statement_file():
    f = outline(STATEMENT)
    assert f.imports == ["Mathlib"]
    assert f.credit == "someone-1"
    assert f.source == "https://oeis.org/A000001"
    assert f.namespaces == ["OMA.S_oeis_a000001"]
    assert f.module_docs[0].startswith("# A000001")
    assert [(d.kind, d.name) for d in f.decls] == [("def", "IsoRel"), ("def", "gnu"), ("theorem", "main")]
    assert f.decl("gnu").modifiers == ("noncomputable",)
    assert f.decl("gnu").doc == "`gnu n`: the number of groups of order `n`."
    main = f.decl("main")
    assert main.doc == "Conjectures 1 and 2."
    assert main.statement() == (
        "(∀ n : ℕ, 1 ≤ n → ∃ k : ℕ, gnu^[k] n = 1) ∧\n    (∀ i j : ℕ, gnu i * gnu j ≤ gnu (i * j))"
    )
    assert f.decl("gnu").statement() == "Nat.card (Quot (IsoRel n))"


def test_reduction_file():
    f = outline(REDUCTION)
    assert f.credit == "bennybuoy"
    h1, h2, main = f.decl("H1"), f.decl("H2"), f.decl("main")
    assert h1.doc.startswith("For each fixed valuation")
    assert h1.statement().startswith("∀ k : ℕ, ∃ C : ℕ")
    assert h1.statement().endswith(".card ≤ C")
    assert h2.modifiers == ("private",)
    assert h2.doc is None
    assert (
        h2.note
        == "Some fixed power of two excludes the residue class of minus one.\n(second line of the note)"
    )
    # A := inside the statement does not end it.
    assert h2.statement() == "∃ d : ℕ, ∀ n : ℕ, let m := n + 1; ¬ 2 ^ d ∣ m"
    assert main.statement() == "H1 → H2 → OMA.R_Erdos1052_erdos_1052_R1_H2_R4.H1"


def test_identifiers_and_tactics_ignore_comments():
    f = outline(REDUCTION)
    ids = f.identifiers()
    assert {"Nat.Prime.two_le", "Finset.sum_le_sum", "Erdos1052.IsUnitaryPerfect"} <= ids
    assert "Fake.name_in_comment" not in ids
    assert f.tactic_counts() == {"simp": 1, "omega": 1}


def test_theorem_with_binders_and_attributes():
    src = (
        "@[category research open, AMS 11]\n"
        "theorem lehmer (f : ℤ[X]) (hi : Irreducible f) :\n"
        "    mahler f ≥ mahler (X^3 - X - 1) := by\n  sorry\n"
    )
    d = outline(src).decls[0]
    assert (d.kind, d.name, d.line) == ("theorem", "lehmer", 1)
    assert d.statement() == "(f : ℤ[X]) (hi : Irreducible f) :\n    mahler f ≥ mahler (X^3 - X - 1)"


def test_term_mode_proof_and_solution_names():
    src = "theorem OMA.solution : type_of% @Erdos1.erdos_1 := fun n => by\n  simp\n"
    d = outline(src).decls[0]
    assert d.name == "OMA.solution"
    assert d.statement() == "type_of% @Erdos1.erdos_1"
