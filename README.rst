Open-problem oracle
===================

Triage for open mathematical problems.

`Left to Solve <https://lefttosolve.com>`_ lists tens of thousands of formal problems and records every
machine-checked proof that automated provers submit against them. This project reads that public record
and answers, for any problem or reduction step:

* how likely it is that a prover delivers an accepted proof within one, three and seven days,
* which system is most likely to deliver it,
* for each system, how likely it is to solve the problem if it attempts it,
* what became of the most similar claims,
* what accepted proofs from the same source turned out to be once reviewed (a new result, a result that
  was already known, or a formal statement that did not say what the problem says).

Every forecast is recorded before its outcome exists and scored afterwards, and the interface shows the
score next to the number: of all earlier forecasts of this size, how many came true.

Two parts do the work. A retrieval layer indexes the formal claims, with every item stamped by the time
it became true, so the index can be queried as it stood on any past day. A prediction layer turns problem
facts, activity and the fate of similar claims into forecasts that are checked forward in time.

.. image:: docs/architecture.png
   :alt: Sources, point-in-time warehouse, retrieval and forecasting, ledger and interface
   :width: 100%

.. image:: docs/results.png
   :alt: Measured results: forecasts scored forward in time and what each retrieval technique added
   :width: 100%

Forecasts
---------

The solve forecast is a daily rate compounded over the days ahead (``opo.predict.forecaster``):

* a gradient-boosted model of "falls within a day", fitted on rows that only know their own past;
* a level correction refitted every morning on the newest day whose outcome is known, held out of the
  fit, with a further shift per age band and kind;
* for long-open nodes, a correction per source and per number of attempts, learned from a week of
  forecasts made before their outcomes;
* a survival product for the three- and seven-day windows;
* a split of the chance between the systems that deliver proofs, from who has work open on the node
  (``opo.predict.solvers``). System names are grouped by spelling rules only; no system is named in the
  code. The split describes delivery under the present deployment of each system, not what a system could
  do if pointed at a node: failed attempts leave no public trace.

If a system takes a problem on, does it finish it?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The solve forecast mixes two things: whether anyone gets round to a problem and whether they succeed once
they do. ``opo.predict.engagement`` separates out the second for each system, as far as the public record
allows. A system *takes a problem on* the first time it submits anything in the problem's tree while it is
open (a proof, a reduction, a step, or a pull request later closed unmerged) and *finishes* if the problem
is then solved within seven days with that system credited. Only about one start in sixteen is an
immediate success; the rest are reductions that may or may not close and attempts that are turned down.

A model of that outcome, given the problem and the system, was tested walking forward (4,306 starts over
six days, each scored by a model that only knew windows already closed): 19% forecast against 21%
finished, ranked correctly 78% of the time, against 62% for a table of each system's average. Two details
matter. A window takes a week to close, so the model is always asked about problems a week older than any
it learned from; features that count hours are left out, and the level is anchored to all closed windows.
And levels per system are uneven where a system's form changed inside that week.

What this cannot see is an attempt that ends with nothing submitted. Those records are private by the
site's own choice. The number is therefore the chance of finishing *given that the system got far enough
to submit something*: an upper view of what a system can do with a problem, shown next to the solve
forecast and not in place of it.

If a system attempts a problem, does it solve it?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Whoever runs a prover knows what the public record cannot show: the problems it was pointed at and came
back from with nothing. Put those in ``data/attempts.csv`` (never committed), one attempt per line:

.. code-block:: text

    node,system,started,outcome
    Some.problem_id,prover-name,2026-12-01,nothing

with ``outcome`` one of ``solved``, ``submitted`` (something was submitted, the problem was not settled)
or ``nothing``. The share of logged attempts that led to any submission is then multiplied with the
finish model:

    P(solved | attempted) = P(something is submitted | attempted) x P(finished | something submitted)

and every problem shows, for each system, the chance that it solves the problem if it attempts it. A
system with ten or more logged attempts gets its own submission rate; others use the rate of the whole
log. The rate is shown with its plausible range, because logs are short, and it speaks for problems like
the ones their owner chose to attempt.

To follow particular systems, name them in ``OPO_FOCUS_SYSTEMS`` (comma-separated, spelled the way
submitters spell them; a local setting, never part of the code). Every forecast then also shows the
chance that one of them delivers the proof, the problem list can be sorted by it, and the accuracy page
scores it separately.

A systems page lists what each system has delivered: accepted proofs, how many were of nodes open over
a week or after failed attempts, and what reviews said of them.

``opo forecast`` replays every past day as it would have been forecast that morning, records today's
forecast in a hash-chained ledger and writes the scoreboard. On the first 23 days of the record
(about a million scored forecasts):

==========  ================  ======  ===================  =================
Window      Forecast, mean    Solved  Ranked correctly     Calibration error
==========  ================  ======  ===================  =================
1 day       3.4%              3.9%    90%                  0.7 points
3 days      7.5%              10.4%   89%                  2.9 points
7 days      12.8%             19.5%   88%                  6.8 points
==========  ================  ======  ===================  =================

A fourteen-day window is forecast as well. Only the first days of the record can score it yet, so its
figures on the accuracy page rest on few days from an unusual week.

"Ranked correctly" is the chance that a node that was solved had the higher forecast of a solved and an
unsolved node. Long-open nodes are forecast closely (open over two weeks: 3.7% forecast against 2.6%
solved within seven days). Fresh nodes are under-forecast at three and seven days: in the first week of
the record waves of new problems were solved faster than anything before them. The accuracy page shows
all of this by day, by forecast size, by age and by system.

What was tried and dropped, because it measured worse forward in time: models fitted directly on
multi-day outcomes, corrections of the multi-day forecasts from older recorded forecasts, and a forecast
of the review outcome of an accepted proof (ranking 0.66 to 0.69, level off by thirty points, since
reviews arrive in batches). The interface shows the per-source review record instead.

One trap is worth naming. The catalogue is a snapshot of today, and some of its fields are rewritten
after a problem is solved (its status turns to "known", its discussion count grows). Using them as
features leaks the outcome; a test now forbids it.

Retrieval
---------

Formal claims are embedded and indexed with a keyword index over identifier-aware tokens; a query runs
both, fuses the two rankings and can have a second model reread the best candidates. Queries are scored
on questions whose answers come from the warehouse and appeared after a cut-off day (``opo evaluate``).
Over 145,000 claims, the formal statement of an informal problem is the first result for 43% of such
questions and for 61% after rereading (among the first ten: 65% and 73%); a rereading query takes about
two seconds on one GPU. The reranker is the size that fits beside the embedder on a 32 GB card; in a
smaller trial a model twice its size was level on this task and somewhat better at finding reduction
steps.
The embedding model can be fitted to this corpus (``opo tune``): a small low-rank adapter trained on
questions answered before a cut-off day, with the other answers in each batch as the ones to tell apart.
Scored on questions from after the cut-off against a sample of 11,000 claims, twelve minutes of training
on 8,000 pairs moved "find the steps this claim reduces to" from 51% to 88% of answers among the first
ten (first result right: 36% to 64%), and "find the formal statement" from 83% to 91% (63% to 75%). A
tuned model gets its own index beside the untuned one (set ``OPO_EMBEDDER_ADAPTER`` and run
``opo index``), and ``opo evaluate`` refuses an adapter trained on the questions it would be scored on.

A query's embedding can also be corrected by a small learned map, fitted by ridge regression on earlier
questions whose answers are known (``opo adapt``): documents keep their vectors, so nothing is embedded
again. On later questions it helped a little everywhere (reduction steps among the first ten: 33% to
35%; formal statements: 65% to 66%), within the uncertainty of 300 questions. ``opo evaluate`` uses a
map only if it was fitted on questions from before the evaluation's cut-off day.

Reduction strategies, review verdicts and the lemmas cited by accepted proofs are indexed too. Each
problem page shows, for claims like its own: how they were reduced, what reviewers said of them, and
which library lemmas their proofs cited. The last was checked forward in time: of ten lemmas suggested
this way, 48% are cited by the proof that later lands, against 25% for the ten commonest lemmas.

The same embeddings link every claim to its nearest claims (``opo neighbours``); how those neighbours
fared, as of each morning, is evidence in the forecast and is listed on every problem page.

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

Index the claims, link similar ones, forecast and score (the embedding model needs a GPU; forecasts work
without the index, with less evidence):

.. code-block:: sh

    uv sync --extra index
    uv run opo index --kinds claim       # embeddings and keyword index
    uv run opo neighbours                # nearest claims of every claim
    uv run opo forecast                  # replay, today's forecast, scoreboard
    uv run opo tune --cutoff 2026-12-10  # optional: fit the embedder to the corpus (then re-index)
    uv run opo adapt --cutoff 2026-12-10 # optional: fit the query maps on earlier questions
    uv run opo evaluate                  # retrieval scores on later questions

After the first build, one command does the daily round: fetch what changed, rebuild, check, forecast
and score. It stops before forecasting if the data checks fail.

.. code-block:: sh

    uv run opo refresh            # add --index to embed new claims as well (needs a GPU)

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
