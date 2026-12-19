"""Attempts that left no public trace: the owner's own log.

The public record only shows an attempt once something has been submitted. Whoever runs a prover knows
the rest: which problems it was pointed at and came back from with nothing. A log of those attempts is
what turns "the chance of finishing once something is submitted" into "the chance of solving the problem
if it is attempted":

    P(solved | attempted)  =  P(something is submitted | attempted)  x  P(finished | something submitted)

The second factor is the finish model, learned from the public record. The first comes from the log: the
share of logged attempts that led to any submission, with an interval, because logs are short.

The log is a CSV file kept outside the repository, one attempt per line:

    node,system,started,outcome
    Some.problem_id,prover-name,2026-12-01,nothing

``outcome`` is ``solved`` (the problem was settled by the attempt), ``submitted`` (something was
submitted, the problem was not settled) or ``nothing``. Lines starting with ``#`` are ignored.

A short log from one person is a narrow window: it speaks for problems like the ones that person chose to
attempt, and its rate is applied to every problem alike. Both are stated wherever the number is shown.
"""

from pathlib import Path

import pandas as pd
from scipy.stats import beta

from opo.predict.solvers import resolve

OUTCOMES = ("solved", "submitted", "nothing")
COLUMNS = ("node", "system", "started", "outcome")
MIN_FOR_OWN_RATE = 10


def read_log(path: Path) -> pd.DataFrame:
    """The attempt log; empty if there is no file. Raises on an outcome it does not know."""
    if not path.exists():
        return pd.DataFrame(columns=list(COLUMNS))
    log = pd.read_csv(path, comment="#", dtype=str, keep_default_na=False, skipinitialspace=True)
    missing = [c for c in ("node", "system", "outcome") if c not in log.columns]
    if missing:
        raise ValueError(f"attempt log {path} lacks the column(s) {', '.join(missing)}")
    if "started" not in log.columns:
        log["started"] = ""
    log = log[list(COLUMNS)].apply(lambda column: column.str.strip())
    log["outcome"] = log["outcome"].str.lower()
    unknown = sorted(set(log["outcome"]) - set(OUTCOMES))
    if unknown:
        raise ValueError(f"attempt log {path}: unknown outcome(s) {', '.join(unknown)}")
    return log[log["node"] != ""].reset_index(drop=True)


def _rate(part: pd.DataFrame) -> dict:
    n = len(part)
    submitted = int(part["outcome"].isin(["solved", "submitted"]).sum())
    solved = int((part["outcome"] == "solved").sum())
    # Jeffreys prior: half an attempt each way, so a short log cannot say "never" or "always".
    a, b = submitted + 0.5, n - submitted + 0.5
    return {
        "attempts": n,
        "submitted": submitted,
        "solved": solved,
        "rate": float(a / (a + b)),
        "low": float(beta.ppf(0.05, a, b)),
        "high": float(beta.ppf(0.95, a, b)),
    }


def submission_rates(log: pd.DataFrame, systems: list[str]) -> dict:
    """How often a logged attempt led to any submission: over the whole log, and per system where the
    log has enough attempts by it. ``systems`` are the roster keys that names in the log are matched to."""
    if log.empty:
        return {}
    key = log["system"].map(lambda name: (resolve([name], systems) or [None])[0])
    out = {"all": _rate(log), "systems": {}}
    for system, part in log.groupby(key):
        if len(part) >= MIN_FOR_OWN_RATE:
            out["systems"][system] = _rate(part)
    return out


def rate_for(rates: dict, system: str) -> float | None:
    """The submission rate to use for a system: its own if the log has enough of it, else the log's."""
    if not rates:
        return None
    own = rates.get("systems", {}).get(system)
    return float((own or rates["all"])["rate"])
