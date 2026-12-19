"""Which system delivers the proof.

The solve forecast says whether an accepted proof arrives. This module splits that chance between the
systems that deliver proofs, using the system recorded on every accepted proof and on every pull request.

System names are whatever submitters wrote, so the same system appears under many spellings. Names are
grouped by rules that know nothing about any particular system: punctuation and effort words are dropped,
a team of systems is filed under its lead, and a short name that is the tail of a more common longer name
joins it. Nothing here lists a system by name.

The split is a share model: among nodes that fell within a day, which system did it, given the node and
who has work open on it. A system's chance is the solve chance times its share. It describes delivery
under the present deployment of each system; it is not a measurement of what a system could do if it were
pointed at the node, which the public record cannot show because failed attempts leave no trace.
"""

import re
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

from opo.predict.dataset import feature_columns
from opo.store.warehouse import Warehouse

DAY = pd.Timedelta(days=1)
OTHER = "other"
UNRECORDED = "unrecorded"
LABEL = "solved_by_1d"
PREFIX = "system_"
# Words that describe how hard a system was asked to think, not which system it is.
EFFORT = frozenset({"low", "medium", "high", "xhigh", "max", "thinking", "extended"})
_TEAM = re.compile(r"-with-|-\+-|\+|,|/| and ")


def canonical(name: str | None) -> str | None:
    """A spelling-independent key for a system name; the lead system when several are named."""
    if not isinstance(name, str) or not name.strip():
        return None
    text = name.lower().strip().replace(".", "-").replace("_", "-").replace(" ", "-")
    lead = _TEAM.split(text)[0].strip("-")
    return "-".join(part for part in lead.split("-") if part and part not in EFFORT) or None


def merge_short_names(counts: pd.Series) -> dict[str, str]:
    """Map a name to a more common name it is the tail of, e.g. ``nova-2`` to ``acme-nova-2``."""
    keys = list(counts.index)
    out = {}
    for key in keys:
        hosts = [h for h in keys if h != key and h.endswith("-" + key) and counts[h] > counts[key]]
        if hosts:
            out[key] = max(hosts, key=lambda h: counts[h])
    return out


def resolve(names: list[str], keys: list[str]) -> list[str]:
    """Roster keys meant by loosely typed system names, in roster order.

    A name matches a key when its words appear in the key in the same order and next to each other, so
    ``nova 2.5`` finds ``acme-nova-2-5``. A name that matches several keys takes the first, which is the
    one with the most proofs. Names that match nothing are dropped.
    """
    found = []
    for name in names:
        want = (canonical(name) or "").split("-")
        if want == [""]:
            continue
        for key in keys:
            have = key.split("-")
            if any(have[i : i + len(want)] == want for i in range(len(have) - len(want) + 1)):
                found.append(key)
                break
    return [k for k in keys if k in set(found)]


@dataclass
class SolverRecord:
    """Who solved what and who had work open, with system names already grouped."""

    solved: pd.DataFrame  # id, root, solved_at, system
    pulls: pd.DataFrame  # node, root, system, created_at, ended_at
    roster: list[str]  # the systems that get their own share, most proofs first
    names: dict[str, str]  # group key -> the spelling most often used for it

    @property
    def columns(self) -> list[str]:
        return [*self.roster, OTHER]


def build_record(solved: pd.DataFrame, pulls: pd.DataFrame, size: int = 14) -> SolverRecord:
    """Group names and pick the roster. Both frames carry the raw name in ``model``."""
    solved, pulls = solved.copy(), pulls.copy()
    solved["solved_at"] = pd.to_datetime(solved["solved_at"], utc=True)
    for column in ("created_at", "ended_at"):
        pulls[column] = pd.to_datetime(pulls[column], utc=True)
    solved["key"], pulls["key"] = solved["model"].map(canonical), pulls["model"].map(canonical)
    counts = pd.concat([solved["key"], pulls["key"]]).value_counts()
    alias = merge_short_names(counts)
    names = {}
    for frame in (solved, pulls):
        frame["key"] = frame["key"].map(lambda k: alias.get(k, k))
    spelled = pd.concat([solved[["key", "model"]], pulls[["key", "model"]]]).dropna()
    for key, group in spelled.groupby("key"):
        names[key] = group["model"].value_counts().index[0]
    roster = list(solved["key"].fillna(UNRECORDED).value_counts().head(size).index)
    for frame in (solved, pulls):
        key = frame["key"].fillna(UNRECORDED)
        frame["system"] = key.where(key.isin(roster), OTHER)
    names[UNRECORDED], names[OTHER] = "not recorded", "another system"
    return SolverRecord(
        solved=solved[["id", "root", "solved_at", "system"]],
        pulls=pulls[["node", "root", "system", "created_at", "ended_at"]],
        roster=roster,
        names=names,
    )


def read_record(w: Warehouse, size: int = 14) -> SolverRecord:
    solved = w.con.execute(
        """
        SELECT n.id, n.root, n.solved_at, coalesce(s.model, p.model) AS model
        FROM nodes n
        LEFT JOIN solves s ON s.node = n.id
        LEFT JOIN pulls p ON p.number = n.solved_pr
        WHERE n.solved_at IS NOT NULL
        """
    ).df()
    pulls = w.con.execute(
        """
        SELECT p.node, n.root, p.model, p.created_at, coalesce(p.merged_at, p.closed_at) AS ended_at
        FROM pulls p JOIN nodes n ON n.id = p.node
        """
    ).df()
    return build_record(solved, pulls, size)


FACTS_SQL = """
SELECT n.id, n.kind, date_diff('minute', n.target_at, n.solved_at) / 60.0 AS hours_open,
       (SELECT any_value(outcome) FROM solves s WHERE s.node = n.id) AS outcome,
       (SELECT count(*) FROM pulls p
        WHERE p.node = n.id AND p.merged_at IS NULL AND p.closed_at < n.solved_at) AS failed_before
FROM nodes n WHERE n.solved_at IS NOT NULL
"""
LONG_OPEN_HOURS = 168.0
MANY_FAILURES = 2


def profiles(record: SolverRecord, facts: pd.DataFrame, now: pd.Timestamp) -> list[dict]:
    """What each roster system has delivered so far, from the record alone.

    ``facts`` has one row per solved node: id, kind, hours_open (how long it could be worked on before it
    fell), outcome (the review's word, if any) and failed_before (pull requests closed unmerged before
    the solve). The counts describe what a system has done under its deployment; they are not a
    measurement of what it could do.
    """
    frame = record.solved.drop_duplicates("id").merge(facts.drop_duplicates("id"), on="id", how="left")
    week = frame["solved_at"] > now - 7 * DAY
    out = []
    for system in record.columns:
        mine = frame[frame["system"] == system]
        if mine.empty:
            continue
        problems = mine[mine["kind"] == "problem"]
        reviewed = problems[problems["outcome"].isin(["open", "known", "misstated"])]
        out.append(
            {
                "system": system,
                "name": record.names.get(system, system),
                "proofs": len(mine),
                "last_week": int(week[mine.index].sum()),
                "problems": len(problems),
                "steps": int((mine["kind"] == "step").sum()),
                "long_open": int((mine["hours_open"] > LONG_OPEN_HOURS).sum()),
                "after_failures": int((mine["failed_before"] >= MANY_FAILURES).sum()),
                "reviewed": len(reviewed),
                "new": int((reviewed["outcome"] == "open").sum()),
                "known": int((reviewed["outcome"] == "known").sum()),
                "misstated": int((reviewed["outcome"] == "misstated").sum()),
            }
        )
    return out


def _counts(frame: pd.DataFrame, key: str, columns: list[str]) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=columns, dtype=float)
    return frame.groupby([key, "system"]).size().unstack(fill_value=0).reindex(columns=columns, fill_value=0)


def system_features(record: SolverRecord, rows: pd.DataFrame) -> pd.DataFrame:
    """Per-system columns for rows of one or more landmarks, each read as of its own landmark.

    For every roster system: pull requests it has open on the node, pull requests it has ever opened in the
    node's tree, nodes it has solved in the tree, and its share of everything solved in the last day.
    """
    columns = record.columns
    parts = []
    for landmark, group in rows.groupby("landmark"):
        opened = record.pulls[record.pulls["created_at"] <= landmark]
        live = opened[opened["ended_at"].isna() | (opened["ended_at"] > landmark)]
        done = record.solved[record.solved["solved_at"] <= landmark]
        last_day = done[done["solved_at"] > landmark - DAY]
        share = last_day["system"].value_counts(normalize=True).reindex(columns, fill_value=0.0)
        on_node = _counts(live, "node", columns).reindex(group["id"]).fillna(0).to_numpy()
        in_tree = _counts(opened, "root", columns).reindex(group["root"]).fillna(0).to_numpy()
        solved_in_tree = _counts(done, "root", columns).reindex(group["root"]).fillna(0).to_numpy()
        part = {}
        for i, system in enumerate(columns):
            part[f"{PREFIX}open_{i}"] = on_node[:, i]
            part[f"{PREFIX}tree_pulls_{i}"] = in_tree[:, i]
            part[f"{PREFIX}tree_solved_{i}"] = solved_in_tree[:, i]
            part[f"{PREFIX}day_share_{i}"] = float(share[system])
        parts.append(pd.DataFrame(part, index=group.index))
    return pd.concat(parts).loc[rows.index] if parts else pd.DataFrame(index=rows.index)


def delivered_by(record: SolverRecord, rows: pd.DataFrame, days: int = 1) -> pd.Series:
    """The system that solved each row's node within ``days`` of its landmark, empty where none did."""
    solved = record.solved.drop_duplicates("id").set_index("id")
    when = rows["id"].map(solved["solved_at"])
    who = rows["id"].map(solved["system"])
    inside = (when > rows["landmark"]) & (when <= rows["landmark"] + days * DAY)
    inside = inside.fillna(False).to_numpy(dtype=bool)
    return pd.Series(np.where(inside, who.to_numpy(dtype=object), None), index=rows.index, dtype=object)


@dataclass
class ShareModel:
    """Among nodes that fall, the share of each system."""

    columns: list[str]
    half_life_days: float = 3.0
    trees: int = 200
    seed: int = 0
    features: list[str] = field(default_factory=list)
    model: lgb.LGBMClassifier | None = None
    prior: np.ndarray | None = None
    seen: list[str] = field(default_factory=list)

    def fit(self, rows: pd.DataFrame) -> "ShareModel":
        """Fit on rows whose node fell within a day; ``rows`` carries the system columns and the label."""
        rows = rows[rows[LABEL].notna()]
        self.features = [*feature_columns(rows), *[c for c in rows.columns if c.startswith(PREFIX)]]
        age = (rows["landmark"].max() - rows["landmark"]).dt.total_seconds() / 86400.0
        weights = np.power(0.5, age / self.half_life_days).to_numpy()
        totals = pd.Series(weights, index=rows.index).groupby(rows[LABEL]).sum()
        self.prior = (totals / totals.sum()).reindex(self.columns, fill_value=0.0).to_numpy()
        self.seen = [c for c in self.columns if c in set(rows[LABEL])]
        if len(self.seen) < 2 or len(rows) < 200:
            self.model = None
            return self
        code = {system: i for i, system in enumerate(self.seen)}
        self.model = lgb.LGBMClassifier(
            objective="multiclass",
            n_estimators=self.trees,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_lambda=5.0,
            random_state=self.seed,
            verbose=-1,
            n_jobs=8,
        )
        self.model.fit(rows[self.features], rows[LABEL].map(code), sample_weight=weights)
        return self

    def shares(self, rows: pd.DataFrame) -> pd.DataFrame:
        """One column per system, each row summing to one."""
        out = pd.DataFrame(0.0, index=rows.index, columns=self.columns)
        if self.model is None:
            out.loc[:, :] = self.prior
            return out
        p = self.model.predict_proba(rows[self.features])
        for position, code in enumerate(self.model.classes_):
            out[self.seen[int(code)]] = p[:, position]
        return out
