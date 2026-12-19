"""What accepted proofs have turned out to be.

A proof can be accepted and still not settle the problem: reviewers later sort accepted results into new
results, results that were already known, and formal statements that did not say what the problem says.

No forecast of that outcome is made. It was tried and measured forward in time, with the catalogue
fields, the claim embedding and the verdicts on similar claims: ranking stayed weak (0.66 to 0.69, where
0.5 is guessing) and the level was off by thirty points or more, because reviews arrive in batches that
change the mix from week to week and cover under half of the solved problems. A number that unreliable
would make the solve forecast worse, not better. What is reported instead is the plain record: for each
source, how many accepted proofs were reviewed and what the reviews said.
"""

import pandas as pd

from opo.store.warehouse import Warehouse

OUTCOMES = {"open": "new", "known": "known", "misstated": "misstated"}

RECORD_SQL = """
SELECT count(*) AS solved,
       count(*) FILTER (WHERE s.outcome IN ('open', 'known', 'misstated')) AS reviewed,
       count(*) FILTER (WHERE s.outcome = 'open') AS new,
       count(*) FILTER (WHERE s.outcome = 'known') AS known,
       count(*) FILTER (WHERE s.outcome = 'misstated') AS misstated
FROM solves s JOIN problems p ON p.id = s.node
WHERE NOT s.is_step AND p.source IS NOT DISTINCT FROM ?
"""


def read_labels(w: Warehouse) -> pd.DataFrame:
    """Reviewed outcome of each solved catalogue problem: id, outcome (new, known or misstated), solved_at."""
    frame = w.con.execute(
        "SELECT node AS id, outcome, solved_at FROM solves "
        "WHERE NOT is_step AND outcome IN ('open', 'known', 'misstated')"
    ).df()
    frame["outcome"] = frame["outcome"].map(OUTCOMES)
    return frame.drop_duplicates("id")


def source_record(con, source: str | None) -> dict[str, int]:
    """Counts of accepted proofs from one source: solved, reviewed, and each review outcome."""
    row = con.execute(RECORD_SQL, [source]).fetchall()[0]
    return dict(zip(("solved", "reviewed", "new", "known", "misstated"), (int(v) for v in row), strict=True))
