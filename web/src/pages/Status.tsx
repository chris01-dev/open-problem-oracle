import { api } from '../api'
import { Async, Section } from '../components/Bits'
import { anyOf, count, dateTime } from '../format'
import { useLoad } from '../hooks'

const SOURCE_LABEL: Record<string, string> = {
  site_snapshot: 'Catalogue and results',
  reviews_snapshot: 'Review verdicts',
  library_snapshot: 'Library declaration index',
  erdos_snapshot: 'Erdős status file',
  content_time: 'Repository files',
}

const parse = (raw: string) => {
  try {
    return JSON.parse(raw) as unknown
  } catch {
    return raw
  }
}

function Forecasts() {
  const board = useLoad('scoreboard', (s) => api.scoreboard(s))
  if (board.state !== 'ready') return null
  const b = board.data
  const rows: [string, string][] = [
    ['Latest forecast is for', dateTime(b.latest)],
    ['Last run', dateTime(b.made_at ?? null)],
    ['Record reaches', dateTime(b.known_until ?? null)],
    ['Days recorded live, before their outcome', count(b.live_days)],
    ['Days replayed from the record', count(b.replayed_days)],
    ['Live ledger', b.ledger_problems.length === 0 ? 'verifies' : `FAILS: ${b.ledger_problems.join('; ')}`],
    ['Evidence from similar claims', b.neighbour_evidence ? 'in use' : 'not built (run opo neighbours)'],
    ['Focus systems', b.focus?.names?.length ? anyOf(b.focus.names) : 'none set'],
  ]
  return (
    <Section title="Forecasts">
      <table className="table">
        <tbody>
          {rows.map(([k, v]) => (
            <tr key={k}>
              <td>{k}</td>
              <td>{v}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Section>
  )
}

export default function Status() {
  const status = useLoad('status', (s) => api.status(s))
  return (
    <Async value={status}>
      {(s) => (
        <>
          <Section title="Warehouse">
            <table className="table">
              <thead>
                <tr>
                  <th>Nodes</th>
                  <th className="num">Total</th>
                  <th className="num">With a formal target</th>
                  <th className="num">Open</th>
                  <th className="num">Solved</th>
                </tr>
              </thead>
              <tbody>
                {s.nodes.map((n) => (
                  <tr key={n.kind}>
                    <td>{n.kind === 'step' ? 'Reduction steps' : 'Catalogue problems'}</td>
                    <td className="num">{count(n.total)}</td>
                    <td className="num">{count(n.with_target)}</td>
                    <td className="num">{count(n.open)}</td>
                    <td className="num">{count(n.solved)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="muted">Latest recorded event: {dateTime(s.last_event_at)}</p>
          </Section>
          <Forecasts />
          <Section title="Sources">
            <table className="table">
              <thead>
                <tr>
                  <th>Source</th>
                  <th>As of</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(SOURCE_LABEL).map(([key, label]) => {
                  const value = s.sources[key] ? parse(s.sources[key]) : null
                  return (
                    <tr key={key}>
                      <td>{label}</td>
                      <td>{typeof value === 'string' ? dateTime(value) : <span className="muted">not loaded</span>}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </Section>
        </>
      )}
    </Async>
  )
}
