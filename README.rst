Open-problem oracle
===================

Triage for open mathematical problems.

`Left to Solve <https://lefttosolve.com>`_ lists tens of thousands of formal problems and records every
machine-checked proof submitted against them. This project reads that public record and answers, for any
problem or reduction step:

* how likely it is to get an accepted proof in the next days,
* how likely its formal statement is to be mis-stated,
* how likely the result is already known,
* which open leaf of a reduction tree is worth the most,

and shows the evidence behind each number: similar problems and how they ended, related hypotheses,
library lemmas and review verdicts.

Two parts do the work. A retrieval layer indexes problems, formal statements, reductions, proofs and
reviews, with every item stamped by the time it became true, so the index can be queried as it stood on
any past day. A prediction layer turns retrieved evidence and problem metadata into calibrated forecasts,
and every forecast is logged and scored once the outcome is known.

Status
------

The data layer is in place. Retrieval comes next, then forecasts and the interface.

Data layer
----------

Everything is fetched from public sources and kept locally:

* the problem catalogue, the credited results and the reported returns (daily snapshot of the site),
* the review verdicts, with their dated reasons,
* every pull request of the source repository (a resumable log, topped up by update time),
* the source repository itself: its mainline commit log, and the reduction, statement and proof files of the
  newest commit, read straight from the object store without a checkout,
* the declaration index of the Lean mathematical library and the public Erdős problem status file.

The files are parsed (hypotheses of each reduction, the claim and definitions of each statement, the lemmas
each proof cites) and loaded into one DuckDB file. From there a timeline is derived: when each statement,
reduction and proof was merged, when each node could first be worked on and when it fell.

The source repository's history is too large to read file by file, so the file behind each merge is worked
out from the pull request title, the commit message and the credit record, and every derived date keeps the
evidence it rests on. The result was checked against the exact file listing of a past commit: statements
and reductions are reconstructed with no false entries and over 99% of the true ones.

All later stages read the warehouse through point-in-time views (``opo.store.asof``): a fact is visible at
a moment only if it was true by then, so features computed for a past day cannot see its future.

Requirements
------------

* Python 3.12 and `uv <https://docs.astral.sh/uv/>`_
* Node 20 or newer for the web interface

Getting started
---------------

.. code-block:: sh

    uv sync
    uv run opo info

Build the warehouse (the first run takes a while; later runs only fetch what changed):

.. code-block:: sh

    export OPO_GITHUB_TOKEN=...          # any token; raises the request limit
    uv run opo snapshot site             # catalogue and credited results
    uv run opo snapshot reviews
    uv run opo snapshot library
    uv run opo snapshot erdos
    uv run opo pulls                     # pull-request log
    uv run opo mirror                    # commit log and files
    uv run opo build --lookups 5000      # load, parse, derive the timeline
    uv run opo quality                   # completeness and consistency report

Run the API and the web interface:

.. code-block:: sh

    uv run opo serve

    cd web
    npm install
    npm run dev

Settings are read from ``OPO_*`` environment variables or a ``.env`` file; ``opo info`` prints the resolved
values. All local state (snapshots, mirror, warehouse, indexes, models) lives under ``data/`` and is never
committed.

Development
-----------

.. code-block:: sh

    uv run ruff check .
    uv run pytest

Data and licences
-----------------

No problem text is stored in this repository. Snapshots are fetched from the public site and from
`its repository <https://github.com/lefttosolve2/open-math-agents>`_ (code and Lean files under Apache-2.0;
problem texts from the OEIS, MathOverflow and Wikipedia under CC BY-SA 4.0). The fetchers space out their
requests, reuse existing snapshots and stay within the site's robots rules.
