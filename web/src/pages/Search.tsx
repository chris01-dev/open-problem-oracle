import { useState, type FormEvent } from 'react'
import { useSearchParams } from 'react-router-dom'
import { api } from '../api'
import { Async, Lean } from '../components/Bits'
import { NodeLine } from '../components/NodeList'
import { useLoad } from '../hooks'

const RELATIONS = [
  ['formalises', 'its formal statement'],
  ['reduces_to', 'steps it could be reduced to'],
  ['same_methods', 'problems settled by the same methods'],
]

function Results({ q, relation, rerank }: { q: string; relation: string; rerank: boolean }) {
  const found = useLoad(`search:${relation}:${rerank}:${q}`, (s) => api.search(q, relation, rerank, s))
  return (
    <Async value={found}>
      {(r) =>
        r.results.length === 0 ? (
          <p className="muted pad">Nothing in the index comes close to this.</p>
        ) : (
          <>
            <p className="result-count">
              {r.results.length} closest claims{r.reranked ? ', the best of them reread and reordered' : ''}
            </p>
            <ul className="rows">
              {r.results.map((hit) => (
                <NodeLine key={hit.id} node={hit}>
                  <Lean code={hit.excerpt} />
                </NodeLine>
              ))}
            </ul>
          </>
        )
      }
    </Async>
  )
}

export default function Search() {
  const [params, setParams] = useSearchParams()
  const q = params.get('q') ?? ''
  const relation = params.get('relation') ?? 'formalises'
  const rerank = params.get('rerank') === '1'
  const [text, setText] = useState(q)
  const [kind, setKind] = useState(relation)
  const [careful, setCareful] = useState(rerank)

  const submit = (e: FormEvent) => {
    e.preventDefault()
    const next = new URLSearchParams()
    if (text.trim()) next.set('q', text.trim())
    next.set('relation', kind)
    if (careful) next.set('rerank', '1')
    setParams(next)
  }

  return (
    <>
      <form className="search-form" onSubmit={submit}>
        <label htmlFor="search-text">A statement, in words, in LaTeX or in Lean</label>
        <textarea
          id="search-text"
          value={text}
          onChange={(e) => setText(e.target.value)}
          rows={4}
          placeholder="Every even integer greater than 2 is the sum of two primes."
          autoFocus
        />
        <div className="search-options">
          <label>
            Find{' '}
            <select value={kind} onChange={(e) => setKind(e.target.value)}>
              {RELATIONS.map(([value, label]) => (
                <option key={value} value={value}>
                  {label}
                </option>
              ))}
            </select>
          </label>
          <label title="A second, larger model rereads the thirty best candidates. Slower.">
            <input type="checkbox" checked={careful} onChange={(e) => setCareful(e.target.checked)} /> Reread the
            best candidates
          </label>
          <button type="submit" disabled={text.trim().length < 3}>
            Search
          </button>
        </div>
        <p className="muted small">
          The first search loads the models and can take a minute. Searching reads every formal claim in the index
          by meaning and by the symbols they share.
        </p>
      </form>
      {q.length >= 3 && <Results q={q} relation={relation} rerank={rerank} />}
    </>
  )
}
