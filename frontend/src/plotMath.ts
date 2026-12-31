/** Turn channel values into positions and colours on the plot. */
import type { Model } from './api'

import type { Meaning } from './widgets'

export interface AxisSettings {
  log: boolean
  reverse: boolean
  low: number | null
  high: number | null
  /** What numbers on the axis stood for when its limits were set. See `meaningOf`. */
  meaning?: Meaning
}
export const plainAxis: AxisSettings = { log: false, reverse: false, low: null, high: null }

/** Positions on the plot run from 0 to `size` across the shown range. */
export interface Scale {
  low: number
  high: number
  size: number
  settings: AxisSettings
}

export const SIZE = 1000

const scaled = (value: number, log: boolean) => (log ? Math.log10(value) : value)

export function toPlot(scale: Scale, value: number): number {
  const { low, high, size, settings } = scale
  const at = ((scaled(value, settings.log) - low) / (high - low)) * size
  return settings.reverse ? size - at : at
}

export function fromPlot(scale: Scale, position: number): number {
  const { low, high, size, settings } = scale
  const at = settings.reverse ? size - position : position
  const value = low + (at / size) * (high - low)
  return settings.log ? 10 ** value : value
}

/** Draw a closed outline whose edges are straight in the units of the data. On a log axis they become curves, and
 * whatever is at zero or less has no place, so there may be several separate pieces. */
export function curvedPieces(corners: number[][], scales: Scale[]): number[][][] {
  // Stop far enough outside the plot that nobody sees the ends.
  const lowest = scales.map(({ low, high, settings }) => (settings.log ? 10 ** (2 * low - high) : -Infinity))
  const pieces: number[][][] = []
  let joined = false
  corners.forEach((from, i) => {
    const to = corners[(i + 1) % corners.length]
    let [start, end] = [0, 1]
    lowest.forEach((limit, axis) => {
      const [a, b] = [from[axis], to[axis]]
      if (a < limit && b < limit) end = -1
      else if (a < limit) start = Math.max(start, (limit - a) / (b - a))
      else if (b < limit) end = Math.min(end, (limit - a) / (b - a))
    })
    if (start >= end) {
      joined = false
      return
    }
    const place = (t: number) => scales.map((scale, axis) =>
      toPlot(scale, Math.max(lowest[axis], from[axis] + (to[axis] - from[axis]) * t)))
    const points = [place(start)]
    /** Add points until the pieces between them look straight. */
    const follow = (t0: number, p0: number[], t1: number, p1: number[], depth: number) => {
      const middle = (t0 + t1) / 2
      const at = place(middle)
      const [dx, dy] = [p1[0] - p0[0], p1[1] - p0[1]]
      const off = Math.abs(dx * (at[1] - p0[1]) - dy * (at[0] - p0[0])) / (Math.hypot(dx, dy) || 1)
      if (depth < 3 || (off > 0.3 && depth < 14)) {
        follow(t0, p0, middle, at, depth + 1)
        follow(middle, at, t1, p1, depth + 1)
      } else points.push(p1)
    }
    follow(start, points[0], end, place(end), 0)
    if (joined && start === 0) pieces.at(-1)!.push(...points.slice(1))
    else pieces.push(points)
    joined = end === 1
  })
  return pieces
}

export function range(columns: Float32Array[], log = false): [number, number] {
  let [low, high] = [Infinity, -Infinity]
  for (const column of columns) {
    for (const value of column) {
      if (!Number.isFinite(value) || (log && value <= 0)) continue
      if (value < low) low = value
      if (value > high) high = value
    }
  }
  if (low > high) return log ? [1, 10] : [0, 1]
  return low === high ? (log ? [low / 2, high * 2] : [low - 1, high + 1]) : [low, high]
}

/** Limits as they can be used: rounded like the values, which arrive with less precision than people type, or 0.2
 * would be more than 0.2. Leaves out text that is not a number, and zero on a log scale, which has no place for it. */
function limitsOf({ low, high, log }: AxisSettings): [number | null, number | null] {
  const usable = (limit: number | null) =>
    (limit !== null && !Number.isNaN(limit) && (!log || limit > 0) ? Math.fround(limit) : null)
  return [usable(low), usable(high)]
}

/** Whether the limits leave room for nothing at all. */
export function limitsConflict(settings: AxisSettings): boolean {
  const [low, high] = limitsOf(settings)
  return low !== null && high !== null && low > high
}

/** Whether a value is within the limits that people chose, whatever range is drawn. */
export function withinLimits(settings: AxisSettings): (value: number) => boolean {
  const [low, high] = limitsOf(settings)
  return (value) => (low === null || value >= low) && (high === null || value <= high)
}

/** Scales for each axis. With `square`, one unit is the same length along every axis. */
export function makeScales(
  axes: { columns: Float32Array[]; settings: AxisSettings }[], square: boolean, shape = [1, 0.7, 0.7],
): Scale[] {
  const ends = axes.map(({ columns, settings }) => {
    const [least, most] = range(columns, settings.log).map((v) => scaled(v, settings.log))
    const found: [number, number] = Number.isFinite(least) && Number.isFinite(most) && most > least ? [least, most] : [0, 1]
    if (limitsConflict(settings)) return found
    const [low, high] = limitsOf(settings).map((v) => (v === null ? null : scaled(v, settings.log)))
    const [from, to] = [low ?? found[0], high ?? found[1]]
    if (to > from) return [from, to]
    // All of the values are beyond a limit, or both limits are the same. Make room by moving an end that
    // nobody chose, or else both.
    const room = settings.log ? 1 : Math.max(Math.abs(from), Math.abs(to)) / 10 || 1
    if (high === null) return [from, from + room]
    return low === null ? [to - room, to] : [from - room, to + room]
  })
  const widest = Math.max(...ends.map(([low, high]) => high - low))
  return axes.map(({ settings }, i) => {
    const [low, high] = ends[i]
    return { low, high, settings, size: square ? ((high - low) / widest) * SIZE : SIZE * shape[i] }
  })
}

/** Enough digits to tell a label from its neighbours, which are `step` away. */
function label(value: number, step: number): string {
  if (value === 0) return '0'
  const places = Math.floor(Math.log10(step) + 1e-9)
  const digits = Math.max(0, Math.floor(Math.log10(Math.abs(value)) + 1e-9) - places)
  return Math.abs(value) >= 1e6 || step < 1e-4
    ? value.toExponential(Math.min(digits, 12)) : value.toFixed(Math.max(0, -places))
}

function evenly(low: number, high: number, count: number) {
  const rough = (high - low) / count
  const magnitude = 10 ** Math.floor(Math.log10(rough))
  const ratio = rough / magnitude
  const step = (ratio < 1.5 ? 1 : ratio < 3.5 ? 2 : ratio < 7.5 ? 5 : 10) * magnitude
  const found = []
  for (let i = Math.ceil(low / step - 1e-6); i <= high / step + 1e-6; i++) {
    found.push({ value: i * step, label: label(i * step, step) })
  }
  return found
}

/** Round values to label, between two positions on the plot. */
export function ticks(scale: Scale, from: number, to: number, count = 6) {
  const ends = [from, to].map((position) => {
    const { low, high, size, settings } = scale
    const at = settings.reverse ? size - position : position
    return low + (at / size) * (high - low)
  })
  const [low, high] = [Math.min(...ends), Math.max(...ends)]
  if (!(high > low)) return []
  let found: { value: number; label: string }[] = []
  if (!scale.settings.log) found = evenly(low, high, count)
  else if (high - low < 1) found = evenly(10 ** low, 10 ** high, count).filter((t) => t.value > 0)
  else {
    // Label 1, 2 and 5 in each power of ten, or fewer when there are many powers.
    const step = Math.max(1, Math.ceil((high - low) / 8))
    for (let p = Math.floor(low / step) * step; p <= high; p += step) {
      for (const lead of high - low < 3 ? [1, 2, 5] : [1]) {
        const value = lead * 10 ** p
        if (value >= 10 ** low * 0.9999 && value <= 10 ** high * 1.0001) found.push({ value, label: label(value, 10 ** p) })
      }
    }
  }
  return found.map((t) => ({ at: toPlot(scale, t.value), label: t.label }))
}

/** Whether a position is inside an outline. */
export function insideOutline(x: number, y: number, outline: [number, number][]): boolean {
  let inside = false
  for (let i = 0, j = outline.length - 1; i < outline.length; j = i++) {
    const [ax, ay] = outline[i]
    const [bx, by] = outline[j]
    if ((ay > y) !== (by > y) && x < ((bx - ax) * (y - ay)) / (by - ay) + ax) inside = !inside
  }
  return inside
}

type Rgb = [number, number, number]
const hex = (colour: string): Rgb =>
  [1, 3, 5].map((i) => Number.parseInt(colour.slice(i, i + 2), 16)) as Rgb

export const COLOUR_MAPS: Record<string, string[]> = {
  Rainbow: ['#30123b', '#4662d7', '#36aaf9', '#1ae4b6', '#72fe5e', '#c8ef34', '#faba39', '#f66b19', '#ca2a04', '#7a0403'],
  Viridis: ['#440154', '#414487', '#2a788e', '#22a884', '#7ad151', '#fde725'],
  'Blue to red': ['#053061', '#2166ac', '#92c5de', '#e8e8e8', '#f4a582', '#b2182b', '#67001f'],
  'Pale to red': ['#f1dfd6', '#f4a582', '#d6604d', '#b2182b', '#67001f'],
  Heat: ['#3b0000', '#c00000', '#ff6a00', '#ffc400', '#fff3a0'],
  Autumn: ['#ff0000', '#ffff00'],
  HSV: ['#ff0000', '#ffff00', '#00ff00', '#00ffff', '#0000ff', '#ff00ff', '#ff0000'],
  Prism: ['#ff0000', '#ff8000', '#ffff00', '#00ff00', '#0000ff', '#aa00ff', '#ff0000', '#ff8000', '#ffff00', '#00ff00', '#0000ff', '#aa00ff'],
  Bone: ['#101018', '#50506c', '#8fa7a7', '#d8e8e8'],
}
const SERIES = [
  '#0072b2', '#d55e00', '#009e73', '#cc79a7', '#e69f00', '#56b4e9', '#7a5195', '#8c564b', '#5a7d2a', '#444444',
  '#e6194b', '#3cb44b', '#4363d8', '#f032e6', '#9a6324', '#808000', '#000075', '#469990', '#fabed4', '#aaffc3',
]
/** A different colour for each series. After the chosen ones, step around the colour wheel. */
export function seriesColour(i: number): string {
  if (i < SERIES.length) return SERIES[i]
  const [hue, light] = [(i * 137.5) % 360, [0.35, 0.5, 0.65][i % 3]]
  const part = (n: number) => {
    const k = (n + hue / 30) % 12
    const value = light - 0.7 * Math.min(light, 1 - light) * Math.max(-1, Math.min(k - 3, 9 - k, 1))
    return Math.round(255 * value).toString(16).padStart(2, '0')
  }
  return `#${part(0)}${part(8)}${part(4)}`
}
export const gradient = (map: string) => `linear-gradient(to top, ${COLOUR_MAPS[map].join(', ')})`

export function colourByValue(
  values: Float32Array, map: string, [low, high]: [number, number], log: boolean, reverse: boolean,
  opacity: number,
): Uint8Array {
  const stops = COLOUR_MAPS[map].map(hex)
  if (reverse) stops.reverse()
  const table = new Uint8Array(256 * 3)
  for (let i = 0; i < 256; i++) {
    const at = (i / 255) * (stops.length - 1)
    const left = Math.min(Math.floor(at), stops.length - 2)
    for (let c = 0; c < 3; c++) {
      table[3 * i + c] = stops[left][c] + (at - left) * (stops[left + 1][c] - stops[left][c])
    }
  }
  const [from, to] = [scaled(low, log), scaled(high, log)]
  const colours = new Uint8Array(values.length * 4)
  for (let i = 0; i < values.length; i++) {
    const at = (scaled(values[i], log) - from) / (to - from || 1)
    if (Number.isNaN(at)) {
      colours.set([170, 170, 170, opacity], 4 * i)
      continue
    }
    const place = 3 * Math.round(255 * Math.min(Math.max(at, 0), 1))
    colours[4 * i] = table[place]
    colours[4 * i + 1] = table[place + 1]
    colours[4 * i + 2] = table[place + 2]
    colours[4 * i + 3] = opacity
  }
  return colours
}

export function colourByRegion(values: Float32Array, model: Model, opacity: number, none: string): Uint8Array {
  const outside = hex(none)
  const known = model.colours.map(hex)
  const colours = new Uint8Array(values.length * 4)
  for (let i = 0; i < values.length; i++) {
    const [r, g, b] = known[values[i] - 1] ?? outside
    colours[4 * i] = r
    colours[4 * i + 1] = g
    colours[4 * i + 2] = b
    colours[4 * i + 3] = values[i] ? opacity : opacity / 2
  }
  return colours
}

export const rgba = (colour: string, opacity: number): [number, number, number, number] =>
  [...hex(colour), opacity]

/** Which of some equal steps along the plot each value is in, or -1. Steps go from low to high even if the axis is
 * flipped, so that a value on an edge always belongs to the same one. */
function stepsOf(scale: Scale, values: Float32Array, steps: number): number[] {
  const { low, high, settings } = scale
  // Compare with the edges themselves, as precise as the values are. Dividing instead can round to the wrong side.
  const edges = Float32Array.from({ length: steps + 1 }, (_, i) => (i === steps ? high : low + (i * (high - low)) / steps))
  return Array.from(values, (value) => {
    const at = Math.fround(scaled(value, settings.log))
    if (!(at >= edges[0] && at <= edges[steps])) return -1
    let step = Math.min(steps - 1, Math.max(0, Math.floor(((at - low) / (high - low)) * steps)))
    while (step > 0 && at < edges[step]) step--
    while (step < steps - 1 && at >= edges[step + 1]) step++
    return step
  })
}

/** How many values fall in each of `bars` equal steps, in the order that they are drawn. */
export function countAlong(scale: Scale, values: Float32Array, bars: number): Float32Array {
  const counts = new Float32Array(bars)
  for (const step of stepsOf(scale, values, bars)) if (step >= 0) counts[step]++
  return scale.settings.reverse ? counts.reverse() : counts
}

/** Finds rows that were not seen before. Cells can be in several series, but should be counted once. */
export function unseenRows(items: { sample: number; rows: Uint32Array }[]) {
  const seen = new Map<number, Uint8Array>()
  for (const { sample, rows } of items) {
    const size = (rows.at(-1) ?? -1) + 1
    if (size > (seen.get(sample)?.length ?? -1)) seen.set(sample, new Uint8Array(size))
  }
  return (sample: number, row: number): boolean => {
    const own = seen.get(sample)!
    if (own[row]) return false
    own[row] = 1
    return true
  }
}

const STEPS = 200
/** The average of `values` along the plot, smoothed over a `width` between 0 and 1. Blank where there are too
 * few points nearby to say. */
export function averageAlong(scale: Scale, across: Float32Array, values: Float32Array, width: number): Float32Array {
  const [sums, counts] = [new Float64Array(STEPS), new Float64Array(STEPS)]
  stepsOf(scale, across, STEPS).forEach((step, i) => {
    if (step < 0 || !Number.isFinite(values[i])) return
    sums[step] += values[i]
    counts[step]++
  })
  const spread = Math.max(width * STEPS, 0.5)
  const averages = Float32Array.from(sums, (_, at) => {
    let [sum, count, near] = [0, 0, 0]
    for (let i = Math.max(0, Math.ceil(at - 3 * spread)); i <= Math.min(STEPS - 1, at + 3 * spread); i++) {
      const weight = Math.exp(-0.5 * ((i - at) / spread) ** 2)
      sum += weight * sums[i]
      count += weight * counts[i]
      if (Math.abs(i - at) <= spread) near += counts[i]
    }
    return near ? sum / count : Number.NaN
  })
  return scale.settings.reverse ? averages.reverse() : averages
}
