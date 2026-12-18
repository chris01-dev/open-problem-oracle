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

Early. The skeleton, settings, command line and API stub are in place. The data layer comes next.

Requirements
------------

* Python 3.12 and `uv <https://docs.astral.sh/uv/>`_
* Node 20 or newer for the web interface

Getting started
---------------

.. code-block:: sh

    uv sync
    uv run opo info
    uv run opo serve

    cd web
    npm install
    npm run dev

Settings are read from ``OPO_*`` environment variables or a ``.env`` file; ``opo info`` prints the resolved
values. All local state (snapshots, warehouse, indexes, models) lives under ``data/`` and is never committed.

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
