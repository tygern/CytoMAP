/** Turn loaded points into positions, colours and curves to draw. */
import type { Model } from '../api'
import type { Outline, Series } from '../PlotCanvas'
import {
  averageAlong, colourByRegion, colourByValue, countAlong, limitsConflict, makeScales, plainAxis, range, toPlot,
  type AxisSettings, type Scale,
} from '../plotMath'
import type { Appearance } from './useAppearance'
import type { Draw } from './useChoices'
import type { Item } from './usePoints'

/** The places of the values within a slice. */
export function inSlice(values: Float32Array, { middle, width }: { middle: number; width: number }): Uint32Array {
  // The points have less precision than the limits, so round those to match.
  const [from, to] = [Math.fround(middle - width / 2), Math.fround(middle + width / 2)]
  return Uint32Array.from(values.keys()).filter((i) => values[i] >= from && values[i] <= to)
}

/** Where to draw some of the points, or all of them if `kept` is null. */
export function positionsOf(columns: Float32Array[], kept: Uint32Array | null, scales: Scale[]): Float32Array {
  const length = kept?.length ?? columns[0].length
  const across = scales.length
  const positions = new Float32Array(length * across)
  scales.forEach((scale, axis) => {
    for (let i = 0; i < length; i++) positions[across * i + axis] = toPlot(scale, columns[axis][kept ? kept[i] : i])
  })
  return positions
}

/** A colour for each of the kept points, from the values or regions in one column. */
export function coloursOf(
  values: Float32Array, kept: Uint32Array | null, alpha: number, model: Model | undefined,
  limits: [number, number], { log, reverse }: AxisSettings, { map, noRegion }: Appearance,
): Series['colours'] {
  const own = kept
    ? kept.reduce((all, row, i) => { all[i] = values[row]; return all }, new Float32Array(kept.length)) : values
  return model ? colourByRegion(own, model, alpha, noRegion) : colourByValue(own, map, limits, log, reverse, alpha)
}

/** The lowest and highest values to colour: the limits that were typed, where they can be used, or those of the points. */
export function colourLimits(columns: Float32Array[], settings: AxisSettings): [number, number] {
  const { log, low, high } = settings
  const found = range(columns, log)
  const usable = (limit: number | null, other: number) =>
    (limit === null || Number.isNaN(limit) || (log && limit <= 0) ? other : limit)
  if (limitsConflict(settings)) return found
  return [usable(low, found[0]), usable(high, found[1])]
}

interface Curve { id: string; colour: string; values: Float32Array }

/** The height of a histogram or average at each place along the horizontal scale. */
export function heightsOf(
  item: Item, used: Uint32Array, total: number, draw: Draw, along: Scale, { bars, percent, smoothness }: Appearance,
): Float32Array {
  const [across, heights] = [0, 1].map((axis) => Float32Array.from(used, (at) => item.columns[axis][at]))
  if (draw !== 'histogram') return averageAlong(along, across, heights, smoothness)
  const counts = countAlong(along, across, bars)
  return percent ? counts.map((v) => (100 * v) / (total || 1)) : counts
}

/** Lines for some curves, and the vertical scale that suits them. */
export function drawCurves(curves: Curve[], draw: Draw, [along, up]: Scale[], bars: number): { scales: Scale[]; lines: Outline[] } {
  const settings = draw === 'histogram' ? { ...plainAxis, low: 0 } : up.settings
  const [height] = makeScales([{ columns: curves.map((c) => c.values), settings }], false, [up.size / 1000])
  const lines = curves.flatMap(({ id, colour, values }): Outline[] => {
    if (draw === 'histogram') {
      const step = along.size / bars
      const points = [...values].flatMap((v, i) => [[i * step, toPlot(height, v)], [(i + 1) * step, toPlot(height, v)]])
      return [{ id: `curve-${id}`, colour, points, kind: 'area' as const }]
    }
    // Leave gaps where there is nothing to average.
    const pieces: number[][][] = [[]]
    values.forEach((v, i) => {
      const at = toPlot(height, v)
      if (Number.isFinite(at)) pieces.at(-1)!.push([((i + 0.5) / values.length) * along.size, at])
      else if (pieces.at(-1)!.length) pieces.push([])
    })
    return pieces.filter((p) => p.length > 1)
      .map((points, i) => ({ id: `curve-${id}-${i}`, colour, points, kind: 'line' as const }))
  })
  return { scales: [along, height], lines }
}
