import { Link } from 'react-router-dom'
import type { Forecast, Track } from '../api'
import { count, percent, shortDate } from '../format'

/** A bar for what happened with a mark for what was forecast, on a shared 0 to 100% track. */
export function Gauge({ value, mark, label }: { value: number; mark?: number; label: string }) {
  return (
    <span className="gauge" title={label} role="img" aria-label={label}>
      <span className="gauge-fill" style={{ width: `${Math.min(100, 100 * value)}%` }} />
      {mark !== undefined && <span className="gauge-mark" style={{ left: `${Math.min(100, 100 * mark)}%` }} />}
    </span>
  )
}

function TrackLine({ track }: { track: Track | null }) {
  if (!track)
    return <p className="muted small">No forecasts this size have been scored yet, so this one has no track record.</p>
  return (
    <p className="muted small">
      Of {count(track.n)} earlier forecasts between {percent(track.low)} and {percent(track.high)},{' '}
      <strong>{percent(track.solved)}</strong> were solved in time.
    </p>
  )
}

export function ForecastCard({ forecast }: { forecast: Forecast }) {
  const main = forecast.horizons[forecast.horizons.length - 1]
  if (!main) return null
  const rest = forecast.horizons.slice(0, -1)
  return (
    <div className="forecast">
      <p className="forecast-lead">
        <span className="forecast-number">{percent(main.chance)}</span>
        <span>chance of an accepted proof within {main.days} days</span>
      </p>
      <Gauge value={main.chance} label={`${percent(main.chance)} within ${main.days} days`} />
      <TrackLine track={main.track} />
      <dl className="forecast-rest">
        {rest.map((h) => (
          <div key={h.days}>
            <dt>Within {h.days === 1 ? 'a day' : `${h.days} days`}</dt>
            <dd>{percent(h.chance)}</dd>
          </div>
        ))}
      </dl>
      {forecast.systems.length > 0 && (
        <>
          <h3>Most likely to deliver it</h3>
          <ul className="forecast-systems">
            {forecast.systems.map((s) => (
              <li key={s.system}>
                <span className="forecast-system">{s.name}</span>
                <Gauge value={s.share} label={`${s.name}: ${percent(s.share)} of the chance`} />
                <span className="num">{percent(s.chance)}</span>
              </li>
            ))}
          </ul>
        </>
      )}
      <p className="muted small">
        Forecast for {shortDate(forecast.landmark)}
        {forecast.live ? ', recorded before the outcome was known' : ', reconstructed from the record'}. It counts
        any accepted proof and says nothing yet about whether the formal statement is faithful.{' '}
        <Link to="/scoreboard">How accurate these are</Link>
      </p>
    </div>
  )
}
