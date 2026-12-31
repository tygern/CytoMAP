/** Outlines and spots, as they are saved and as they are drawn. */
import type { Point, Project, Sample } from '../api'
import type { Outline } from '../PlotCanvas'
import { curvedPieces, insideOutline, unseenRows } from '../plotMath'
import { key } from '../widgets'
import type { Plot } from './usePlot'
import type { Item } from './usePoints'

export const OUTLINE_COLOUR = '#cc3311'

export const rectangle = (a: Point, b: Point): Point[] => [a, [b[0], a[1]], b, [a[0], b[1]]]

/** How a gate is saved in each of some samples, to notice when that changes. */
export const savedGate = (samples: Sample[], path: string[]) =>
  JSON.stringify(samples.toSorted((a, b) => a.id - b.id).map((s) => {
    const gate = s.gates.find((g) => key(g.path) === key(path))
    return gate && [gate.axes, gate.points, gate.log]
  }))
export const savedDrawing = (project: Project, name: string) => JSON.stringify(project.drawings[name]?.parts)

/** Whether these are the same cells in the same places, whatever else is known about them. */
export const samePlaces = (before: Item[], after: Item[]) =>
  before.length === after.length && before.every((item) => {
    const other = after.find((l) => l.id === item.id)
    const same = (a: Uint32Array | Float32Array, b: typeof a) => a.length === b.length && a.every((v, i) => Object.is(v, b[i]))
    return other !== undefined && same(item.rows, other.rows)
      && [0, 1].every((axis) => same(item.columns[axis], other.columns[axis]))
  })

/** How many different cells of the series on the plot are inside an outline. */
export function countShown(outline: Point[], { series, keptOf }: Plot, front: Item[]): number {
  const isNew = unseenRows(front)
  let seen = 0
  for (const { id, positions } of series) {
    const item = front.find((l) => l.id === id)
    if (!item) continue
    for (let i = 0; i < positions.length / 2; i++) {
      if (insideOutline(positions[2 * i], positions[2 * i + 1], outline)
        && isNew(item.sample, item.rows[keptOf[id]?.[i] ?? i])) seen++
    }
  }
  return seen
}

/** Saved drawings as they look on a plot. They are straight on the tissue, and so curved when an axis is logarithmic. */
export function drawingLines(project: Project, names: string[], { show, scales, in3d }: Plot): Outline[] {
  const bent = scales.slice(0, 2).some((s) => s.settings.log)
  return names.flatMap((name) => {
    const drawing = project.drawings[name]!
    const colour = drawing.colour || OUTLINE_COLOUR
    return drawing.parts.flatMap((part, i): Outline[] => {
      const id = `drawing-${name}-${i}`
      if (drawing.kind === 'spots')
        return [{ id, colour, kind: 'dots', points: show(part).filter((point) => point.every(Number.isFinite)) }]
      if (!bent) return [{ id, colour, points: show(part) }]
      return curvedPieces(part, scales.slice(0, 2)).map((points, j) => ({
        id: `${id}-${j}`, colour, kind: 'line', points: points.map((p) => (in3d ? [...p, 0] : p)),
      }))
    })
  })
}
