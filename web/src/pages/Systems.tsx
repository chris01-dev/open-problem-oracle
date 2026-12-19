import { api, type Scoreboard, type SystemProfile } from '../api'
import { Async, Section } from '../components/Bits'
import { Gauge } from '../components/Forecast'
import { count, percent } from '../format'
import { useLoad } from '../hooks'

function share(part: number, whole: number): string {
  return whole > 0 ? percent(part / whole) : ''
}

function Record({ rows, focus }: { rows: SystemProfile[]; focus: Set<string> }) {
  const most = Math.max(...rows.map((r) => r.proofs))
  return (
    <table className="table">
      <thead>
        <tr>
          <th>System</th>
          <th className="num">Accepted proofs</th>
          <th>Share of the largest</th>
          <th className="num">In the last week</th>
          <th className="num" title="Proofs of nodes that had been open for more than a week">
            Open over a week
          </th>
          <th className="num" title="Proofs of nodes on which at least two pull requests had been closed unmerged">
            After failed attempts
          </th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.system} className={focus.has(r.system) ? 'row-focus' : undefined}>
            <td>{r.name}</td>
            <td className="num">{count(r.proofs)}</td>
            <td>
              <Gauge value={r.proofs / most} label={`${r.name}: ${count(r.proofs)} accepted proofs`} />
            </td>
            <td className="num">{count(r.last_week)}</td>
            <td className="num">
              {count(r.long_open)} <span className="muted">({share(r.long_open, r.proofs)})</span>
            </td>
            <td className="num">
              {count(r.after_failures)} <span className="muted">({share(r.after_failures, r.proofs)})</span>
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function Reviews({ rows, focus }: { rows: SystemProfile[]; focus: Set<string> }) {
  return (
    <table className="table">
      <thead>
        <tr>
          <th>System</th>
          <th className="num">Problems proved</th>
          <th className="num">Reviewed</th>
          <th className="num">New result</th>
          <th className="num">Already known</th>
          <th className="num">Statement mis-stated</th>
          <th>New results among the reviewed</th>
        </tr>
      </thead>
      <tbody>
        {rows
          .filter((r) => r.problems > 0)
          .map((r) => (
            <tr key={r.system} className={focus.has(r.system) ? 'row-focus' : undefined}>
              <td>{r.name}</td>
              <td className="num">{count(r.problems)}</td>
              <td className="num">{count(r.reviewed)}</td>
              <td className="num">
                {count(r.new)} <span className="muted">({share(r.new, r.reviewed)})</span>
              </td>
              <td className="num">
                {count(r.known)} <span className="muted">({share(r.known, r.reviewed)})</span>
              </td>
              <td className="num">
                {count(r.misstated)} <span className="muted">({share(r.misstated, r.reviewed)})</span>
              </td>
              <td>
                {r.reviewed > 0 && (
                  <Gauge
                    value={r.new / r.reviewed}
                    label={`${r.name}: ${share(r.new, r.reviewed)} of reviewed proofs were new results`}
                  />
                )}
              </td>
            </tr>
          ))}
      </tbody>
    </table>
  )
}

function Page({ board }: { board: Scoreboard }) {
  const rows = board.profiles ?? []
  if (rows.length === 0) return <p className="muted pad">No system has delivered a proof in the record yet.</p>
  const focus = new Set(board.focus?.systems ?? [])
  return (
    <>
      <p className="lede">
        What each system has delivered so far. Names are grouped from what submitters wrote. These are counts of
        what happened under each system's deployment: a system run on more problems delivers more, and failed
        attempts leave no public trace, so none of this measures what a system could do on a given problem.
      </p>
      <Section title="Accepted proofs">
        <Record rows={rows} focus={focus} />
      </Section>
      <Section
        title="What reviews said of the problems each system proved"
        aside={<span className="muted">reviews cover under half of the proofs</span>}
      >
        <Reviews rows={rows} focus={focus} />
      </Section>
    </>
  )
}

export default function Systems() {
  const board = useLoad('scoreboard', (s) => api.scoreboard(s))
  return <Async value={board}>{(b) => <Page board={b} />}</Async>
}
