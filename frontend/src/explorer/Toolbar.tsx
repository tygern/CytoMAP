import { PICTURES, type PictureKind } from '../saving'
import type { Rows } from './exports'
import type { Choices } from './useChoices'
import type { OutlineInHand } from './useOutline'
import type { Plot } from './usePlot'
import type { Points } from './usePoints'
import type { Scaling } from './useScaling'

/** Draw, adjust and save an outline, or save the plot, with what is on it at the end. */
export function Toolbar({ choices, scaling, points, plot, outline, waiting, onPicture, onCsv }: {
  choices: Choices; scaling: Scaling; points: Points; plot: Plot; outline: OutlineInHand
  /** Whether something is still to come before a picture would be complete. */
  waiting: boolean
  onPicture: (kind: PictureKind) => void; onCsv: (rows: Rows) => void
}) {
  const { data, names, what } = choices
  const { unreadable } = scaling
  const { ready } = points
  const { tool, setTool, vertices, setVertices, parts, setParts, redrawing, closed, busy, begin, stop } = outline
  // Only channels can be recorded as the sides of a cell type. Regions can use anything.
  const gateable = data !== 'cells' || [names.x, names.y].every((id) => id.startsWith('channel:'))
  const rows = plot.visible.reduce((n, l) => n + (plot.keptOf[l.id]?.length ?? l.rows.length), 0)
  /** Whether there is enough of an unfinished drawing to save. */
  const enough = tool === 'spots' ? vertices.length > 0 : vertices.length >= 3 || (parts.length > 0 && !vertices.length)
  return (
    <div className="toolbar">
      {busy ? (
        <>
          <span>
            {tool === 'rectangle' ? 'Click two opposite corners.'
              : tool === 'spots' ? 'Click to place spots.'
                : tool ? 'Click to place at least three corners.' : 'Drag the corners to adjust.'}
          </span>
          {tool === 'polygon' && (
            <button disabled={vertices.length < 3} onClick={() => setTool(null)}>Finish outline</button>
          )}
          {tool === 'outlines' && (
            <button disabled={vertices.length < 3} onClick={() => { setParts([...parts, vertices]); setVertices([]) }}>Add another</button>
          )}
          {redrawing && closed && parts.length > 0 && (
            <>
              <button onClick={() => { setParts([...parts.slice(1), vertices]); setVertices(parts[0]) }}>Next outline</button>
              <button onClick={() => { setVertices(parts[0]); setParts(parts.slice(1)) }}>Remove this outline</button>
            </>
          )}
          {redrawing && closed && (
            <button onClick={() => { setParts([...parts, vertices]); setVertices([]); setTool('outlines') }}>Add another</button>
          )}
          {tool === 'spots' && vertices.length > 0 && (
            <button onClick={() => { outline.typeSpots(vertices); stop() }}>Edit positions…</button>
          )}
          {tool && vertices.length > 0 && <button onClick={() => setVertices(vertices.slice(0, -1))}>Undo</button>}
          {(closed || tool === 'spots' || tool === 'outlines') && (
            <button
              className="primary" onClick={() => outline.setSaving(true)}
              disabled={!ready || (outline.counting && !outline.inside) || (!closed && !enough)}
            >
              Save…
            </button>
          )}
          <button onClick={stop}>Cancel</button>
        </>
      ) : (
        <>
          <button onClick={() => begin('polygon')} disabled={!ready || !gateable}>Draw outline</button>
          <button onClick={() => begin('rectangle')} disabled={!ready || !gateable}>Draw rectangle</button>
          <select
            className="button" aria-label="Save picture" value="" disabled={waiting || unreadable.length > 0}
            onChange={(e) => onPicture(e.target.value as PictureKind)}
          >
            <option value="" hidden>Save picture…</option>
            {Object.keys(PICTURES).map((kind) => <option key={kind} value={kind}>As {kind}</option>)}
          </select>
          <select
            className="button" aria-label="Save as CSV" value="" disabled={!ready || unreadable.length > 0}
            title="Once each, or every row behind each series with a note of whether it could be drawn"
            onChange={(e) => onCsv(e.target.value as Rows)}
          >
            <option value="" hidden>Save as CSV…</option>
            <option value="plotted">{`The ${plot.shownCount.toLocaleString()} ${what} on the plot, once each`}</option>
            <option value="rows">{`All ${rows.toLocaleString()} rows of the series, drawn or not`}</option>
          </select>
        </>
      )}
      {!busy && !gateable && <small>To draw a cell type, choose a channel for each axis.</small>}
      {!busy && unreadable.length > 0 && <small role="alert">{unreadable.join(' and ')} should be a number like 50.5.</small>}
      <p role="status">
        {statusOf(choices, scaling, points, plot, outline.inside)}{outline.unshown && <b> {outline.unshown}</b>}
      </p>
    </div>
  )
}

function statusOf(
  { samples, data, what, narrowed }: Choices, { scales }: Scaling, { loaded, failed, ready }: Points,
  { shownCount, unseen, curves }: Plot, inside: OutlineInHand['inside'],
): string {
  if (failed) return 'Not updated'
  if (loaded && !ready) return 'Updating…'
  if (typeof inside === 'string') return inside
  if (inside) {
    const share = ((100 * inside.inside) / (inside.total || 1)).toFixed(1)
    return `${inside.inside.toLocaleString()} of ${inside.total.toLocaleString()} ${what} (${share}%)`
  }
  if (!loaded) return ''
  const all = samples.reduce((n, s) => n + (data === 'cells' ? s.n_cells : s[data]!.count), 0)
  const shown = `${shownCount.toLocaleString()}${narrowed ? ` of ${all.toLocaleString()}` : ''} ${what}`
  if (!unseen) return shown
  const why = curves && [scales[0].low, scales[0].high].some((v) => v !== null)
    ? 'are outside the limits or have no value' : 'have no value to show on these axes'
  return `${shown}. ${unseen.toLocaleString()} ${why}`
}
