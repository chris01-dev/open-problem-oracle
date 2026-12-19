import { api, type ScoreHorizon, type Scoreboard as Board } from '../api'
import { Async, Section } from '../components/Bits'
import { Gauge } from '../components/Forecast'
import { anyOf, count, dateTime, percent, shortDate } from '../format'
import { useLoad } from '../hooks'

const WITHIN: Record<string, string> = {
  '1': 'Within a day',
  '3': 'Within 3 days',
  '7': 'Within 7 days',
  '14': 'Within 14 days',
}

function Pair({ solved, forecast }: { solved: number; forecast: number }) {
  return (
    <Gauge
      value={solved}
      mark={forecast}
      label={`${percent(solved)} solved, ${percent(forecast)} forecast on average`}
    />
  )
}

function Summary({ board }: { board: Board }) {
  return (
    <table className="table">
      <thead>
        <tr>
          <th>Window</th>
          <th className="num">Forecasts scored</th>
          <th className="num">Forecast, average</th>
          <th className="num">Solved</th>
          <th>Solved against forecast</th>
          <th className="num" title="Chance that a node that was solved had been given a higher forecast than one that was not. 50% is guessing.">
            Ranked correctly
          </th>
          <th className="num" title="Average distance between a forecast and the share solved among forecasts of that size.">
            Calibration error
          </th>
        </tr>
      </thead>
      <tbody>
        {Object.entries(board.horizons).map(([h, row]) => (
          <tr key={h}>
            <td>{WITHIN[h] ?? `Within ${h} days`}</td>
            <td className="num">{count(row.n)}</td>
            <td className="num">{percent(row.forecast)}</td>
            <td className="num">{percent(row.solved)}</td>
            <td>
              <Pair solved={row.solved} forecast={row.forecast} />
            </td>
            <td className="num">{percent(row.auc)}</td>
            <td className="num">{(100 * row.calibration_error).toFixed(1)} pts</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function Bins({ row }: { row: ScoreHorizon }) {
  return (
    <table className="table">
      <thead>
        <tr>
          <th>When the forecast said</th>
          <th className="num">Forecasts</th>
          <th className="num">Forecast, average</th>
          <th className="num">Solved</th>
          <th>Solved against forecast</th>
        </tr>
      </thead>
      <tbody>
        {row.bins.map((b) => (
          <tr key={b.low}>
            <td>
              {percent(b.low)} to {percent(b.high)}
            </td>
            <td className="num">{count(b.n)}</td>
            <td className="num">{percent(b.forecast)}</td>
            <td className="num">{percent(b.solved)}</td>
            <td>
              <Pair solved={b.solved} forecast={b.forecast} />
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function Days({ row }: { row: ScoreHorizon }) {
  return (
    <table className="table">
      <thead>
        <tr>
          <th>Forecast made for</th>
          <th>Kind</th>
          <th className="num">Open nodes</th>
          <th className="num">Forecast, average</th>
          <th className="num">Solved</th>
          <th>Solved against forecast</th>
        </tr>
      </thead>
      <tbody>
        {row.days.map((d) => (
          <tr key={d.landmark}>
            <td>{shortDate(d.landmark)}</td>
            <td>{d.live ? 'recorded live' : 'replayed'}</td>
            <td className="num">{count(d.n)}</td>
            <td className="num">{percent(d.forecast)}</td>
            <td className="num">{percent(d.solved)}</td>
            <td>
              <Pair solved={d.solved} forecast={d.forecast} />
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function Ages({ row }: { row: ScoreHorizon }) {
  return (
    <table className="table">
      <thead>
        <tr>
          <th>Open for</th>
          <th className="num">Forecasts</th>
          <th className="num">Forecast, average</th>
          <th className="num">Solved</th>
          <th>Solved against forecast</th>
        </tr>
      </thead>
      <tbody>
        {row.ages.map((a) => (
          <tr key={a.age}>
            <td>{a.age}</td>
            <td className="num">{count(a.n)}</td>
            <td className="num">{percent(a.forecast)}</td>
            <td className="num">{percent(a.solved)}</td>
            <td>
              <Pair solved={a.solved} forecast={a.forecast} />
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function Systems({ board, days }: { board: Board; days: number }) {
  const rows = board.systems.filter((s) => s.horizon_days === days)
  if (rows.length === 0) return <p className="muted">Not enough scored forecasts yet.</p>
  const top = Math.max(...rows.map((s) => Math.max(s.delivered, s.forecast)))
  return (
    <table className="table">
      <thead>
        <tr>
          <th>System</th>
          <th className="num">Forecast, average</th>
          <th className="num">Delivered</th>
          <th>Delivered against forecast</th>
          <th className="num">Ranked correctly</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((s) => (
          <tr key={s.system}>
            <td>{s.name}</td>
            <td className="num">{percent(s.forecast)}</td>
            <td className="num">{percent(s.delivered)}</td>
            <td>
              <Gauge
                value={s.delivered / top}
                mark={s.forecast / top}
                label={`${s.name}: delivered ${percent(s.delivered)}, forecast ${percent(s.forecast)}`}
              />
            </td>
            <td className="num">{percent(s.auc)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function Focus({ board }: { board: Board }) {
  const focus = board.focus
  if (!focus || Object.keys(focus.horizons).length === 0) return null
  const top = Math.max(...Object.values(focus.horizons).map((r) => Math.max(r.delivered, r.forecast)))
  return (
    <Section title={`Chance that ${anyOf(focus.names)} delivers the proof`} aside={<span className="muted">bars share one scale</span>}>
      <table className="table">
        <thead>
          <tr>
            <th>Window</th>
            <th className="num">Forecasts scored</th>
            <th className="num">Forecast, average</th>
            <th className="num">Delivered</th>
            <th>Delivered against forecast</th>
            <th className="num">Ranked correctly</th>
            <th className="num">Calibration error</th>
          </tr>
        </thead>
        <tbody>
          {Object.entries(focus.horizons).map(([h, row]) => (
            <tr key={h}>
              <td>{WITHIN[h] ?? `Within ${h} days`}</td>
              <td className="num">{count(row.n)}</td>
              <td className="num">{percent(row.forecast)}</td>
              <td className="num">{percent(row.delivered)}</td>
              <td>
                <Gauge
                  value={row.delivered / top}
                  mark={row.forecast / top}
                  label={`delivered ${percent(row.delivered)}, forecast ${percent(row.forecast)}`}
                />
              </td>
              <td className="num">{percent(row.auc)}</td>
              <td className="num">{(100 * row.calibration_error).toFixed(1)} pts</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Section>
  )
}

function Attempts({ board }: { board: Board }) {
  const a = board.attempts
  if (!a || !('all' in a)) return null
  const names = new Map((board.profiles ?? []).map((p) => [p.system, p.name]))
  const rows: [string, typeof a.all][] = [
    ['Whole log', a.all],
    ...Object.entries(a.systems).map(([system, rate]): [string, typeof a.all] => [names.get(system) ?? system, rate]),
  ]
  return (
    <Section title="Your attempt log" aside={<span className="muted">kept on this machine only</span>}>
      <p className="muted small">
        The public record cannot show an attempt that ended with nothing submitted; your log can. Its
        submission rate is multiplied with the chance of finishing to give the chance of solving a problem if
        it is attempted.
      </p>
      <table className="table">
        <thead>
          <tr>
            <th>Attempts by</th>
            <th className="num">Attempts</th>
            <th className="num">Led to a submission</th>
            <th className="num">Solved</th>
            <th className="num">Submission rate used</th>
            <th className="num">Plausible range</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, r]) => (
            <tr key={name}>
              <td>{name}</td>
              <td className="num">{count(r.attempts)}</td>
              <td className="num">{count(r.submitted)}</td>
              <td className="num">{count(r.solved)}</td>
              <td className="num">{percent(r.rate)}</td>
              <td className="num">
                {percent(r.low)} to {percent(r.high)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </Section>
  )
}

function Finish({ board }: { board: Board }) {
  const f = board.finish
  if (!f || !('n' in f)) return null
  return (
    <Section
      title="If a system takes a problem on, does it finish it?"
      aside={<span className="muted">bars share one scale</span>}
    >
      <p className="muted small">
        A system takes a problem on when it first submits anything in the problem's tree. Of {count(f.n)} such
        starts over {f.days} days, scored with a model that only knew windows already closed: forecast{' '}
        {percent(f.forecast)}, finished within {f.window_days} days {percent(f.solved)}, ranked correctly{' '}
        {percent(f.auc)} (a table of each system's average alone: {percent(f.auc_of_system_averages)}).
      </p>
      <table className="table">
        <thead>
          <tr>
            <th>System</th>
            <th className="num">Starts scored</th>
            <th className="num">Forecast, average</th>
            <th className="num">Finished</th>
            <th>Finished against forecast</th>
          </tr>
        </thead>
        <tbody>
          {f.systems.map((s) => (
            <tr key={s.system} className={board.focus?.systems.includes(s.system) ? 'row-focus' : undefined}>
              <td>{s.name}</td>
              <td className="num">{count(s.starts)}</td>
              <td className="num">{percent(s.forecast)}</td>
              <td className="num">{percent(s.finished)}</td>
              <td>
                <Gauge
                  value={s.finished}
                  mark={s.forecast}
                  label={`${s.name}: finished ${percent(s.finished)}, forecast ${percent(s.forecast)}`}
                />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </Section>
  )
}

function Page({ board }: { board: Board }) {
  const longest = '7' in board.horizons ? '7' : Object.keys(board.horizons).at(-1)
  const row = longest ? board.horizons[longest] : null
  if (!row || !longest) return <p className="muted pad">No forecast window has closed yet.</p>
  return (
    <>
      <p className="lede">
        Every open node gets a forecast each morning: the chance that a proof of it is accepted within one, three
        and seven days. Each forecast is scored once its window has closed. The bar is what happened; the mark is
        what was forecast. When they meet, the number meant what it said.
      </p>
      <Section
        title="Overall"
        aside={<span className="muted">record up to {dateTime(board.known_until ?? null)}</span>}
      >
        <Summary board={board} />
        <p className="muted small">
          {count(board.replayed_days)} days were replayed from the record, each using only what was known that
          morning. {count(board.live_days)} {board.live_days === 1 ? 'day has' : 'days have'} been recorded live,
          before the outcome existed
          {board.ledger_problems.length === 0 ? '; the live ledger verifies.' : '; THE LIVE LEDGER FAILS ITS CHECK.'}
        </p>
      </Section>
      <Section title={`Does a number mean what it says? (${(WITHIN[longest] ?? '').toLowerCase()})`}>
        <Bins row={row} />
      </Section>
      <Section title={`Day by day (${(WITHIN[longest] ?? '').toLowerCase()})`}>
        <Days row={row} />
      </Section>
      <Section title={`By how long the node had been open (${(WITHIN[longest] ?? '').toLowerCase()})`}>
        <Ages row={row} />
      </Section>
      <Finish board={board} />
      <Attempts board={board} />
      <Focus board={board} />
      <Section
        title="Which system delivers the proof (within a day)"
        aside={<span className="muted">bars share one scale</span>}
      >
        <Systems board={board} days={1} />
        <p className="muted small">
          A system's chance is the solve chance times its share. It reflects how each system is deployed today, not
          what it could do if pointed at a node: failed attempts leave no public trace.
        </p>
      </Section>
    </>
  )
}

export default function Scoreboard() {
  const board = useLoad('scoreboard', (s) => api.scoreboard(s))
  return <Async value={board}>{(b) => <Page board={b} />}</Async>
}
