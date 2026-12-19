import { useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { api, problemsUrl, type ProblemQuery, type ProblemRow } from '../api'
import { Async, Meter, OutcomeChip, StateChip } from '../components/Bits'
import { MathLine, MathText } from '../components/MathText'
import { ago, anyOf, count, percent, stateOf } from '../format'
import { useDebounced, useLoad } from '../hooks'

const PAGE = 30
const STATES = [
  ['', 'Any state'],
  ['open', 'Open'],
  ['solved', 'Solved'],
  ['no_target', 'No formal target'],
]
const SORTS = [
  ['recent', 'Latest activity'],
  ['likely', 'Most likely to be solved'],
  ['active', 'Most attempts'],
  ['steps', 'Most open steps'],
  ['title', 'Title'],
]

function Row({
  p,
  chanceOf,
  ifTakenOnBy,
  attempted,
}: {
  p: ProblemRow
  chanceOf?: string
  ifTakenOnBy?: string
  attempted?: boolean
}) {
  return (
    <li className="row">
      <div className="row-main">
        <div className="row-title">
          <Link to={`/node/${p.id}`}>
            <MathLine text={p.title || p.id} />
          </Link>
          <StateChip state={stateOf(p)} />
          <OutcomeChip outcome={p.outcome} />
        </div>
        <div className="row-meta">
          <code>{p.id}</code>
          {p.source && <span>{p.source}</span>}
          {(p.fields ?? []).slice(0, 2).map((f) => (
            <span key={f}>{f}</span>
          ))}
        </div>
        {p.excerpt && <MathText text={p.excerpt} className="row-excerpt" />}
      </div>
      <div className="row-side">
        {p.chance !== null && p.chance !== undefined && (
          <span
            className="row-chance"
            title={
              ifTakenOnBy
                ? attempted
                  ? `Chance that ${ifTakenOnBy} solves it within 7 days if it attempts it`
                  : `Chance that ${ifTakenOnBy} finishes it within 7 days once it has submitted work on it`
                : chanceOf
                  ? `Chance that ${chanceOf} delivers an accepted proof within 7 days`
                  : 'Chance of an accepted proof within 7 days'
            }
          >
            <strong>{percent(p.chance)}</strong>
            {ifTakenOnBy ? ` if ${ifTakenOnBy} ${attempted ? 'attempts it' : 'takes it on'}` : ` in 7 days${chanceOf ? `, by ${chanceOf}` : ''}`}
          </span>
        )}
        {p.steps > 0 && <Meter done={p.steps - p.open_steps} total={p.steps} label="reduction steps proved" />}
        <span className="muted">{p.pulls === 1 ? '1 attempt' : `${count(p.pulls)} attempts`}</span>
        {p.last_event_at && <span className="muted">{ago(p.last_event_at)}</span>}
      </div>
    </li>
  )
}

export default function Explore() {
  const [params, setParams] = useSearchParams()
  const [text, setText] = useState(params.get('q') ?? '')
  const q = useDebounced(text, 300)
  const page = Math.max(0, Number(params.get('page') ?? 0))
  const query: ProblemQuery = {
    q: q || undefined,
    state: params.get('state') ?? undefined,
    source: params.get('source') ?? undefined,
    field: params.get('field') ?? undefined,
    sort: params.get('sort') ?? 'recent',
    limit: PAGE,
    offset: page * PAGE,
  }
  const key = problemsUrl(query)
  const list = useLoad(key, (s) => api.problems(query, s))
  const facets = useLoad('facets', (s) => api.facets(s))
  const board = useLoad('scoreboard', (s) => api.scoreboard(s))
  const focusNames = board.state === 'ready' ? (board.data.focus?.names ?? []) : []
  const whom = focusNames.length ? anyOf(focusNames) : 'a system'
  const hasLog = board.state === 'ready' && Boolean(board.data.attempts && 'all' in board.data.attempts)
  const sorts = [
    ...SORTS,
    ...(focusNames.length ? [['focus', `Most likely by ${whom}`]] : []),
    ['finish', hasLog ? `Most solvable if ${whom} attempts it` : `Most finishable if ${whom} takes it on`],
  ]
  const byFocus = params.get('sort') === 'focus' && focusNames.length > 0
  const byFinish = params.get('sort') === 'finish'

  // Keep the address bar in step with the search box without adding a history entry per keystroke.
  useEffect(() => {
    if ((params.get('q') ?? '') === q) return
    const next = new URLSearchParams(params)
    if (q) next.set('q', q)
    else next.delete('q')
    next.delete('page')
    setParams(next, { replace: true })
  }, [q, params, setParams])

  const set = (name: string, value: string) => {
    const next = new URLSearchParams(params)
    if (value) next.set(name, value)
    else next.delete(name)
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
      <div className="toolbar">
        <input
          type="search"
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Search titles, statements and ids"
          aria-label="Search problems"
          autoFocus
        />
        <select value={params.get('state') ?? ''} onChange={(e) => set('state', e.target.value)} aria-label="State">
          {STATES.map(([v, label]) => (
            <option key={v} value={v}>
              {label}
            </option>
          ))}
        </select>
        <select value={params.get('source') ?? ''} onChange={(e) => set('source', e.target.value)} aria-label="Source">
          <option value="">Any source</option>
          {facets.state === 'ready' &&
            facets.data.sources.map((f) => (
              <option key={f.name ?? ''} value={f.name ?? ''}>
                {f.name} ({count(f.n)})
              </option>
            ))}
        </select>
        <select value={params.get('field') ?? ''} onChange={(e) => set('field', e.target.value)} aria-label="Field">
          <option value="">Any field</option>
          {facets.state === 'ready' &&
            facets.data.fields.map((f) => (
              <option key={f.name ?? ''} value={f.name ?? ''}>
                {f.name} ({count(f.n)})
              </option>
            ))}
        </select>
        <select value={params.get('sort') ?? 'recent'} onChange={(e) => set('sort', e.target.value)} aria-label="Sort">
          {sorts.map(([v, label]) => (
            <option key={v} value={v}>
              {label}
            </option>
          ))}
        </select>
      </div>
      <Async value={list}>
        {(data) => (
          <>
            <p className="muted result-count">
              {data.total === 0
                ? 'No problem matches.'
                : `${count(data.total)} ${data.total === 1 ? 'problem' : 'problems'}`}
            </p>
            <ul className="rows">
              {data.items.map((p) => (
                <Row
                  key={p.id}
                  p={p}
                  chanceOf={byFocus ? whom : undefined}
                  ifTakenOnBy={byFinish ? whom : undefined}
                  attempted={hasLog}
                />
              ))}
            </ul>
            {data.total > PAGE && (
              <nav className="pager" aria-label="Pages">
                <button onClick={() => goto(page - 1)} disabled={page === 0}>
                  Previous
                </button>
                <span className="muted">
                  {count(page * PAGE + 1)}–{count(Math.min(data.total, (page + 1) * PAGE))} of {count(data.total)}
                </span>
                <button onClick={() => goto(page + 1)} disabled={(page + 1) * PAGE >= data.total}>
                  Next
                </button>
              </nav>
            )}
          </>
        )}
      </Async>
    </>
  )
}
