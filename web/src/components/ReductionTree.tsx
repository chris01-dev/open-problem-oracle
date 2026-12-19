import { Link } from 'react-router-dom'
import type { TreeNode } from '../api'
import { percent, tail } from '../format'
import { Meter } from './Bits'

type Branch = { node: TreeNode; reductions: { id: string; steps: Branch[] }[] }

function build(nodes: TreeNode[]): Branch | null {
  const root = nodes.find((n) => n.kind === 'problem')
  if (!root) return null
  const byTarget = new Map<string, TreeNode[]>()
  for (const n of nodes) {
    if (n.kind === 'step' && n.target) {
      const list = byTarget.get(n.target) ?? []
      list.push(n)
      byTarget.set(n.target, list)
    }
  }
  const grow = (node: TreeNode): Branch => {
    const groups = new Map<string, TreeNode[]>()
    for (const step of byTarget.get(node.id) ?? []) {
      const key = step.reduction ?? ''
      groups.set(key, [...(groups.get(key) ?? []), step])
    }
    const reductions = [...groups.entries()]
      .sort(([a], [b]) => a.localeCompare(b, undefined, { numeric: true }))
      .map(([id, steps]) => ({
        id,
        steps: steps.sort((a, b) => (a.k ?? 0) - (b.k ?? 0)).map(grow),
      }))
    return { node, reductions }
  }
  return grow(root)
}

const solvedCount = (steps: Branch[]) => steps.filter((s) => s.node.solved_at).length

function Step({ branch, root, current }: { branch: Branch; root: string; current: string }) {
  const { node, reductions } = branch
  const solved = Boolean(node.solved_at)
  return (
    <li className={solved ? 'tree-step solved' : 'tree-step'}>
      <div className={node.id === current ? 'tree-line current' : 'tree-line'}>
        <span className={solved ? 'mark mark-solved' : 'mark mark-open'} aria-label={solved ? 'proved' : 'open'} />
        <Link to={`/node/${node.id}`} className="tree-id">
          {node.kind === 'problem' ? node.id : `H${node.k}`}
        </Link>
        {node.role && <span className="tree-role">{node.role}</span>}
        {!solved && node.chance !== null && node.chance !== undefined && (
          <span className="tree-chance" title="Chance of an accepted proof within 7 days">
            {percent(node.chance)}
          </span>
        )}
        {reductions.length === 0 && (node.below ?? 0) > 0 && (
          <Link to={`/node/${node.id}`} className="tree-more">
            {node.below} more below, {node.open_below ?? 0} open
          </Link>
        )}
      </div>
      {reductions.map((r) => (
        <Reduction key={r.id} id={r.id} steps={r.steps} root={root} current={current} />
      ))}
    </li>
  )
}

function Reduction({ id, steps, root, current }: { id: string; steps: Branch[]; root: string; current: string }) {
  const done = solvedCount(steps)
  const closed = done === steps.length
  // A finished reduction is folded away unless the page is about something inside it.
  const open = !closed || current.startsWith(id + '.')
  return (
    <details className="tree-reduction" open={open}>
      <summary>
        <span className="tree-rname">{tail(id, root)}</span>
        <Meter done={done} total={steps.length} label={`${done} of ${steps.length} hypotheses proved`} />
        {closed && <span className="tree-closed">closed</span>}
      </summary>
      <ul>
        {steps.map((s) => (
          <Step key={s.node.id} branch={s} root={root} current={current} />
        ))}
      </ul>
    </details>
  )
}

export function ReductionTree({ nodes, root, current }: { nodes: TreeNode[]; root: string; current: string }) {
  const tree = build(nodes)
  if (!tree) return null
  if (tree.reductions.length === 0) return <p className="muted">No reduction has been merged for this problem.</p>
  return (
    <ul className="tree">
      <Step branch={tree} root={root} current={current} />
    </ul>
  )
}
