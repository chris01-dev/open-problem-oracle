import { Link, useSearchParams } from 'react-router-dom'
import { api } from '../api'
import { Async } from '../components/Bits'
import { MathText } from '../components/MathText'
import { NodeLine } from '../components/NodeList'
import { count } from '../format'
import { useLoad } from '../hooks'

const PAGE = 30
const SORTS = [
  ['likely', 'Most likely to be proved'],
  ['unlikely', 'Least likely to be proved'],
  ['oldest', 'Open the longest'],
]

export default function Triage() {
  const [params, setParams] = useSearchParams()
  const closes = params.get('closes') ?? 'any'
  const sort = params.get('sort') ?? 'likely'
  const page = Math.max(0, Number(params.get('page') ?? 0))
  const found = useLoad(`triage:${closes}:${sort}:${page}`, (s) => api.triage(closes, sort, page * PAGE, s))
  const set = (key: string, value: string) => {
    const next = new URLSearchParams(params)
    next.set(key, value)
    next.delete('page')
    setParams(next)
  }
  const goto = (n: number) => {
    const next = new URLSearchParams(params)
    if (n > 0) next.set('page', String(n))
    else next.delete('page')
    setParams(next)
    window.scrollTo({ top: 0 })
  }
  return (
    <>
      <p className="lede">
        One step from done. Each of these is the last unproved hypothesis of a reduction: prove it and the
        reduction closes, which settles whatever the reduction was for.
      </p>
      <div className="toolbar">
        <select value={closes} onChange={(e) => set('closes', e.target.value)} aria-label="What it closes">
          <option value="any">Closes any node</option>
          <option value="problem">Closes a catalogue problem</option>
        </select>
        <select value={sort} onChange={(e) => set('sort', e.target.value)} aria-label="Sort">
          {SORTS.map(([value, label]) => (
            <option key={value} value={value}>
              {label}
            </option>
          ))}
        </select>
      </div>
      <Async value={found}>
        {(r) => (
          <>
            <p className="result-count">{count(r.total)} last steps</p>
            <ul className="rows">
              {r.items.map((item) => (
                <NodeLine
                  key={item.id}
                  node={item}
                  lead={
                    <span className="muted">
                      last of {item.hypotheses}
                      {item.closes_problem ? ' · closes the problem' : ''}
                    </span>
                  }
                >
                  {item.role && <MathText text={item.role} className="row-excerpt" />}
                  {!item.closes_problem && (
                    <p className="muted small">
                      Closes <Link to={`/node/${item.target}`}>{item.target}</Link>
                    </p>
                  )}
                </NodeLine>
              ))}
            </ul>
            <div className="pager">
              <button onClick={() => goto(page - 1)} disabled={page === 0}>
                Previous
              </button>
              <span className="muted">
                Page {page + 1} of {Math.max(1, Math.ceil(r.total / PAGE))}
              </span>
              <button onClick={() => goto(page + 1)} disabled={(page + 1) * PAGE >= r.total}>
                Next
              </button>
            </div>
          </>
        )}
      </Async>
    </>
  )
}
