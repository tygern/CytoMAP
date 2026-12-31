import type { Project } from '../api'
import { gradient } from '../plotMath'
import { meaningOf } from '../widgets'
import type { Appearance } from './useAppearance'
import type { Choices } from './useChoices'
import type { Plot } from './usePlot'
import type { Loaded, Points } from './usePoints'

/** The most regions or series to list beside the plot. */
const LISTED = 60

/** What the colours mean. Choosing a region shows only that one, or everything again. */
export function Legend({ project, choices: { settings: { regions }, region, set }, appearance, plot, flipped }: {
  project: Project; choices: Choices; appearance: Appearance; plot: Plot
  /** Whether the scale of the colours runs the other way. */
  flipped: boolean
}) {
  const { map, noRegion, dark } = appearance
  const { colourBy, colourModel, colourLimits, colourTitle, legend } = plot
  const only = (model: string, number: number) => set({
    model, regions: region?.model === model && regions.length === 1 && regions[0] === number ? [] : [number],
    meaning: meaningOf(colourBy, project.models),
  })
  return (
    <div className="legend" style={dark ? { color: '#f2f2f2', background: '#0c0c0fcc' } : undefined}>
      {colourBy && !colourModel && (
        <div className="bar">
          <i style={{ background: gradient(map), transform: flipped ? 'scaleY(-1)' : undefined }} />
          <span>{colourLimits[1]}</span>
          <span>{colourLimits[0]}</span>
          <b>{colourTitle}</b>
        </div>
      )}
      {colourModel && colourModel.names.slice(0, LISTED).map((n, i) => (
        <button key={n + i} title="Show only this region" onClick={() => only(colourModel.name, i + 1)}>
          <i style={{ background: colourModel.colours[i] }} />{n}
        </button>
      ))}
      {colourModel && colourModel.names.length > LISTED && <div>and {colourModel.names.length - LISTED} more</div>}
      {colourModel && <div><i style={{ background: noRegion }} />None</div>}
      {legend.slice(0, LISTED).map(({ name, colour }) => <div key={name}><i style={{ background: colour }} />{name}</div>)}
      {legend.length > LISTED && <div>and {legend.length - LISTED} more</div>}
    </div>
  )
}

/** Everything known about the point that was clicked. */
export function PointDetails({ loaded, picked, plot: { ordered, colourModel, colourAt }, what, onClose }: {
  loaded: Loaded; picked: NonNullable<Points['picked']>; plot: Plot; what: string; onClose: () => void
}) {
  const item = ordered.find((l) => l.id === picked.series)
  if (!item) return null
  const { at } = picked
  const labels = item.columns[colourAt]
  const same = colourModel ? labels.reduce((n, l) => n + Number(l === labels[at]), 0) : 0
  return (
    <div className="picked">
      <button aria-label="Close details" onClick={onClose}>✕</button>
      <b>{item.name}</b>
      {loaded.titles.map((name, i) => (
        <div key={i}>{name}: {colourModel && i === colourAt
          ? colourModel.names[item.columns[i][at] - 1] ?? 'None'
          : Number(item.columns[i]?.[at]?.toPrecision(6))}</div>
      ))}
      {colourModel && <div>{same.toLocaleString()} {what} here ({((100 * same) / labels.length).toFixed(1)}%)</div>}
    </div>
  )
}
