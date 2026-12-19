import type { ReactNode } from 'react'
import { Link } from 'react-router-dom'
import type { NodeFacts } from '../api'
import { nodeName, percent, stateOf } from '../format'
import { OutcomeChip, StateChip } from './Bits'
import { MathLine } from './MathText'

/** One node in a list of search results or similar claims, with what became of it. */
export function NodeLine({ node, lead, children }: { node: NodeFacts; lead?: ReactNode; children?: ReactNode }) {
  return (
    <li className="row">
      <div className="row-main">
        <div className="row-title">
          <Link to={`/node/${node.id}`}>
            <MathLine text={nodeName(node)} />
          </Link>
          <StateChip state={stateOf(node)} />
          <OutcomeChip outcome={node.outcome} />
        </div>
        <div className="row-meta">
          <code>{node.id}</code>
          {node.source && <span>{node.source}</span>}
        </div>
        {children}
      </div>
      <div className="row-side">
        {lead}
        {!node.solved_at && node.chance !== null && (
          <span className="row-chance" title="Chance of an accepted proof within 7 days">
            <strong>{percent(node.chance)}</strong> in 7 days
          </span>
        )}
      </div>
    </li>
  )
}
