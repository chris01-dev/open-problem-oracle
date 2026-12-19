import { Link } from 'react-router-dom'
import type { Forecast, SourceRecord, Track } from '../api'
import { anyOf, count, percent, shortDate } from '../format'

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

/** What reviewed accepted proofs from the same source turned out to be: a record, not a forecast. */
function Record({ source, record }: { source: string; record: SourceRecord }) {
  if (record.reviewed === 0)
    return (
      <p className="muted small">
        No accepted proof from {source} has been reviewed yet, so there is no record of what such proofs turn out
        to be.
      </p>
    )
  const share = (n: number) => percent(n / record.reviewed)
  return (
    <>
      <h3>What accepted proofs from this source turned out to be</h3>
      <dl className="forecast-rest">
        <div>
          <dt>New result</dt>
          <dd>{share(record.new)}</dd>
        </div>
        <div>
          <dt>Already known</dt>
          <dd>{share(record.known)}</dd>
        </div>
        <div>
          <dt>Statement mis-stated</dt>
          <dd>{share(record.misstated)}</dd>
        </div>
      </dl>
      <p className="muted small">
        From {count(record.reviewed)} reviewed of {count(record.solved)} accepted proofs from {source}. This is the
        record so far, not a forecast for this problem.
      </p>
    </>
  )
}

export function ForecastCard({
  forecast,
  source,
  record,
}: {
  forecast: Forecast
  source?: string | null
  record?: SourceRecord | null
}) {
  const main = forecast.horizons.find((h) => h.days === 7) ?? forecast.horizons[forecast.horizons.length - 1]
  if (!main) return null
  const rest = forecast.horizons.filter((h) => h !== main)
  const focusMain = forecast.focus?.horizons.find((h) => h.days === main.days)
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
      {forecast.focus && focusMain && (
        <div className="forecast-focus">
          <p>
            <strong>{percent(focusMain.chance)}</strong> chance
            that {anyOf(forecast.focus.names)} delivers it within {main.days} days
          </p>
          <Gauge
            value={forecast.focus.share}
            label={`${anyOf(forecast.focus.names)}: ${percent(forecast.focus.share)} of the chance`}
          />
        </div>
      )}
      {forecast.finish.length > 0 && (
        <>
          <h3>{forecast.attempt_log ? 'If a system attempts it' : 'If a system takes it on'}</h3>
          <ul className="forecast-systems">
            {forecast.finish.slice(0, 6).map((f) => {
              const value = f.if_attempted ?? f.chance
              const what = forecast.attempt_log ? 'solves it if it attempts it' : 'finishes it once it has submitted work'
              return (
                <li key={f.system} className={f.focus ? 'is-focus' : undefined}>
                  <span className="forecast-system">{f.name}</span>
                  <Gauge value={value} label={`${f.name}: ${percent(value)} chance it ${what}`} />
                  <span className="num">{percent(value)}</span>
                </li>
              )
            })}
          </ul>
          {forecast.attempt_log ? (
            <p className="muted small">
              Chance that the system solves the problem within 7 days if it attempts it. Two things are
              multiplied: how often an attempt leads to any submission ({forecast.attempt_log.submitted} of{' '}
              {forecast.attempt_log.attempts} in your attempt log, taken as {percent(forecast.attempt_log.rate)},
              somewhere between {percent(forecast.attempt_log.low)} and {percent(forecast.attempt_log.high)}), and
              how often the system finishes a problem like this once it has submitted work, from the public
              record. The log is short and holds the problems you chose, so read this as a rough guide.
            </p>
          ) : (
            <p className="muted small">
              Chance that the system finishes the problem within 7 days once it has submitted any work on it,
              judged from how its earlier starts on problems like this one ended. Attempts that end with nothing
              submitted are not public; with an attempt log of your own this becomes the chance of solving it if
              attempted.
            </p>
          )}
        </>
      )}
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
        any accepted proof. <Link to="/scoreboard">How accurate these are</Link>
      </p>
      {source && record && <Record source={source} record={record} />}
    </div>
  )
}
