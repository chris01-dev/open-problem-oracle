import { Link, useParams } from 'react-router-dom'
import { api, type NodeDetail, type Pull, type Reduction, type Review } from '../api'
import { Async, Lean, Meter, OutcomeChip, Section, StateChip } from '../components/Bits'
import { ForecastCard } from '../components/Forecast'
import { MathLine, MathText } from '../components/MathText'
import { NodeLine } from '../components/NodeList'
import { ReductionTree } from '../components/ReductionTree'
import { Timeline } from '../components/Timeline'
import { dateTime, duration, percent, shortDate, stateOf, tail } from '../format'
import { useLoad } from '../hooks'

const VERDICT: Record<string, string> = {
  confirmed: 'Confirmed as a new result',
  flagged: 'Formal statement mis-stated',
  known: 'Already known',
  checked: 'Checked by the community',
}

function Facts({ node }: { node: NodeDetail }) {
  const rows: [string, string][] = []
  if (node.source) rows.push(['Source', node.source])
  if (node.fields?.length) rows.push(['Field', node.fields.join(', ')])
  if (node.prize) rows.push(['Prize', node.prize])
  if (node.target_at) {
    const upper = node.target_basis === 'first evidence' ? ' or earlier' : ''
    rows.push(['Could be worked on from', dateTime(node.target_at) + upper])
  }
  if (node.solved_at) {
    rows.push(['Solved', dateTime(node.solved_at)])
    if (node.target_at) rows.push(['Time to solve', duration(node.target_at, node.solved_at)])
  }
  if (node.stated_by) rows.push(['Formalised by', `@${node.stated_by}`])
  return (
    <dl className="facts">
      {rows.map(([k, v]) => (
        <div key={k}>
          <dt>{k}</dt>
          <dd>{v}</dd>
        </div>
      ))}
    </dl>
  )
}

function Reductions({ items, root }: { items: Reduction[]; root: string }) {
  return (
    <ul className="cards">
      {items.map((r) => (
        <li key={r.id} className="card">
          <div className="card-head">
            <strong>{tail(r.id, root)}</strong>
            <Meter done={r.n_solved} total={r.n_hypotheses} label="hypotheses proved" />
            <span className="muted">
              {r.merged_at ? shortDate(r.merged_at) : ''}
              {r.credit ? ` · @${r.credit}` : ''}
            </span>
          </div>
          {r.strategy && <MathText text={r.strategy.replace(/\n*Credit:\s*@\S+\s*$/, '')} className="small" />}
        </li>
      ))}
    </ul>
  )
}

function Reviews({ items }: { items: Review[] }) {
  return (
    <ul className="cards">
      {items.map((r, i) => (
        <li key={i} className={`card verdict-${r.verdict}`}>
          <div className="card-head">
            <strong>{VERDICT[r.verdict] ?? r.verdict}</strong>
            <span className="muted">
              {r.reviewer === 'community' ? 'community review' : 'maintainer review'}
              {r.reviewed_on ? ` · ${shortDate(r.reviewed_on)}` : ''}
            </span>
          </div>
          {r.reason && <MathText text={r.reason} className="small" />}
          {r.evidence.length > 0 && (
            <ul className="links">
              {r.evidence.slice(0, 6).map((e, j) =>
                e.startsWith('http') ? (
                  <li key={j}>
                    <a href={e} target="_blank" rel="noreferrer">
                      {e.replace(/^https?:\/\//, '').slice(0, 70)}
                    </a>
                  </li>
                ) : null,
              )}
            </ul>
          )}
        </li>
      ))}
    </ul>
  )
}

function Pulls({ items }: { items: Pull[] }) {
  return (
    <table className="table">
      <thead>
        <tr>
          <th>Pull request</th>
          <th>Opened</th>
          <th>Result</th>
          <th>By</th>
          <th>Model family</th>
        </tr>
      </thead>
      <tbody>
        {items.map((p) => (
          <tr key={p.number}>
            <td>#{p.number}</td>
            <td>{dateTime(p.created_at)}</td>
            <td>{p.merged_at ? 'merged' : p.closed_at ? 'closed' : 'open'}</td>
            <td>{p.author ?? ''}</td>
            <td>{p.model_family ?? ''}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function Detail({ node }: { node: NodeDetail }) {
  const tree = useLoad(`tree:${node.root}`, (s) => api.tree(node.root, s))
  const events = useLoad(`events:${node.id}`, (s) => api.events(node.id, s))
  const forecast = useLoad(`forecast:${node.id}`, (s) => api.forecast(node.id, s))
  const similar = useLoad(`similar:${node.id}`, (s) => api.similar(node.id, s))
  const evidence = useLoad(`evidence:${node.id}`, (s) => api.evidence(node.id, s))
  const outcome = node.solves[0]?.outcome
  const isStep = node.kind === 'step'
  return (
    <article>
      <header className="node-head">
        {isStep && (
          <p className="crumbs">
            <Link to={`/node/${node.root}`}>{node.root}</Link>
            <span> › </span>
            <span>{tail(node.id, node.root)}</span>
          </p>
        )}
        <h1>
          <MathLine
            text={node.title || (isStep ? `Hypothesis ${node.k} of ${tail(node.reduction ?? '', node.root)}` : node.id)}
          />
        </h1>
        <div className="node-chips">
          <StateChip state={stateOf(node)} />
          <OutcomeChip outcome={outcome} />
          <code>{node.id}</code>
          {node.ref && (
            <a href={node.ref} target="_blank" rel="noreferrer">
              source
            </a>
          )}
        </div>
      </header>

      <div className="node-grid">
        <div>
          {node.statement && (
            <Section title="Problem">
              <MathText text={node.statement} />
            </Section>
          )}
          {isStep && node.role && (
            <Section title="Role in the reduction">
              <MathText text={node.role} />
              {node.target && (
                <p className="muted">
                  Part of a reduction of <Link to={`/node/${node.target}`}>{node.target}</Link>.
                </p>
              )}
            </Section>
          )}
          {node.claim ? (
            <Section title="Formal claim">
              {node.claim_doc && <MathText text={node.claim_doc} className="small" />}
              <Lean code={node.claim} />
              {node.context && (
                <details className="fold">
                  <summary>Definitions it depends on</summary>
                  <Lean code={node.context} wrap={false} />
                </details>
              )}
            </Section>
          ) : (
            <Section title="Formal claim">
              <p className="muted">No formal statement has been written for this problem yet, so it cannot be proved here.</p>
            </Section>
          )}
          {node.reviews.length > 0 && (
            <Section title="Reviews">
              <Reviews items={node.reviews} />
            </Section>
          )}
          {node.reductions.length > 0 && (
            <Section title="Reductions of this node">
              <Reductions items={node.reductions} root={node.root} />
            </Section>
          )}
          <Section title="Reduction tree">
            <Async value={tree}>
              {(t) => (
                <>
                  <ReductionTree nodes={t.nodes} root={t.root} current={node.id} />
                  {t.partial && (
                    <p className="muted small">
                      This tree has {t.total?.toLocaleString('en-US')} nodes; only the part around this one is drawn.
                      Open a step to see what lies below it.
                    </p>
                  )}
                </>
              )}
            </Async>
          </Section>
          {similar.state === 'ready' && similar.data.items.length > 0 && (
            <Section
              title="Similar claims and what became of them"
              aside={
                <span className="muted">
                  {similar.data.items.filter((i) => i.solved_at).length} of {similar.data.items.length} proved
                </span>
              }
            >
              <ul className="rows">
                {similar.data.items.map((item) => (
                  <NodeLine
                    key={item.id}
                    node={item}
                    lead={<span className="muted">{percent(item.similarity)} alike</span>}
                  >
                    {item.role && <MathText text={item.role} className="row-excerpt" />}
                  </NodeLine>
                ))}
              </ul>
            </Section>
          )}
          {evidence.state === 'ready' && evidence.data.strategies.length > 0 && (
            <Section title="How similar claims were reduced">
              <ul className="rows">
                {evidence.data.strategies.map((item, i) => (
                  <NodeLine
                    key={`${item.id}-${i}`}
                    node={item}
                    lead={<span className="muted">{percent(item.similarity)} alike</span>}
                  >
                    <MathText text={item.text} className="small" />
                  </NodeLine>
                ))}
              </ul>
            </Section>
          )}
          {evidence.state === 'ready' && evidence.data.reviews.length > 0 && (
            <Section title="What reviewers said of similar statements">
              <ul className="rows">
                {evidence.data.reviews.map((item, i) => (
                  <NodeLine
                    key={`${item.id}-${i}`}
                    node={item}
                    lead={<span className="muted">{VERDICT[item.verdict ?? ''] ?? item.verdict}</span>}
                  >
                    <MathText text={item.text} className="small" />
                  </NodeLine>
                ))}
              </ul>
            </Section>
          )}
          {evidence.state === 'ready' && evidence.data.lemmas.length > 0 && (
            <Section
              title="Library lemmas that proofs of similar claims cited"
              aside={<span className="muted">from {evidence.data.lemmas[0].of} proved neighbours</span>}
            >
              <ul className="lemmas">
                {evidence.data.lemmas.map((l) => (
                  <li key={l.name} title={`cited by ${l.proofs} of ${l.of} proofs of similar claims`}>
                    <code>{l.name}</code>
                    <span className="muted">{l.proofs}</span>
                  </li>
                ))}
              </ul>
            </Section>
          )}
          {node.pulls.length > 0 && (
            <Section title="Attempts" aside={<span className="muted">pull requests naming this node</span>}>
              <Pulls items={node.pulls} />
            </Section>
          )}
        </div>
        <aside>
          {forecast.state === 'ready' && (
            <Section title="Forecast">
              <ForecastCard forecast={forecast.data} source={node.source} record={node.source_record} />
            </Section>
          )}
          <Section title="Facts">
            <Facts node={node} />
          </Section>
          <Section title="Timeline">
            <Async value={events}>{(e) => <Timeline events={e.events} />}</Async>
          </Section>
        </aside>
      </div>
    </article>
  )
}

export default function NodePage() {
  const id = useParams()['*'] ?? ''
  const node = useLoad(`node:${id}`, (s) => api.node(id, s))
  return <Async value={node}>{(n) => <Detail node={n} />}</Async>
}
