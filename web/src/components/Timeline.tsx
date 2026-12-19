import type { NodeEvent } from '../api'
import { dateTime } from '../format'

const REVIEW: Record<string, string> = {
  confirmed: 'Review: confirmed as a new result',
  flagged: 'Review: formal statement mis-stated',
  known: 'Review: already known',
  checked: 'Community check: statement faithful, result new',
}

function describe(e: NodeEvent): { text: string; tone: string } {
  const pr = e.pr ? ` #${e.pr}` : ''
  switch (e.type) {
    case 'created':
      return { text: 'Appeared', tone: 'plain' }
    case 'target':
      return { text: 'Formal target available', tone: 'plain' }
    case 'pull_opened':
      return { text: `Pull request${pr} opened${e.detail ? ` (${e.detail})` : ''}`, tone: 'quiet' }
    case 'pull_closed':
      return { text: `Pull request${pr} closed without merging`, tone: 'quiet' }
    case 'reduced':
      return { text: `Reduction merged: ${e.detail ?? ''}`, tone: 'plain' }
    case 'proof':
      return { text: `Proof merged${pr}`, tone: 'good' }
    case 'shorter':
      return { text: `Shorter proof merged${pr}`, tone: 'quiet' }
    case 'solved':
      return { text: `Solved${pr ? ` (credited to${pr})` : ''}`, tone: 'good' }
    default:
      if (e.type.startsWith('review:')) {
        const verdict = e.type.slice('review:'.length)
        const who = e.detail === 'community' ? ' (community)' : ''
        return { text: (REVIEW[verdict] ?? `Review: ${verdict}`) + who, tone: verdict === 'flagged' ? 'bad' : 'plain' }
      }
      return { text: e.type, tone: 'plain' }
  }
}

export function Timeline({ events }: { events: NodeEvent[] }) {
  if (events.length === 0) return <p className="muted">Nothing recorded yet.</p>
  return (
    <ol className="timeline">
      {events.map((e, i) => {
        const d = describe(e)
        return (
          <li key={i} className={`tone-${d.tone}`}>
            <time dateTime={e.happened_at}>{dateTime(e.happened_at)}</time>
            <span>{d.text}</span>
          </li>
        )
      })}
    </ol>
  )
}
