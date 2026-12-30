/** Turn channel values into positions and colours on the plot. */
import type { Model } from './api'

export interface AxisSettings {
  log: boolean
  reverse: boolean
  low: number | null
  high: number | null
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

/** Scales for each axis. With `square`, one unit is the same length along every axis. */
export function makeScales(
  axes: { columns: Float32Array[]; settings: AxisSettings }[], square: boolean, shape = [1, 0.7, 0.7],
): Scale[] {
  const ends = axes.map(({ columns, settings }) => {
    const [low, high] = range(columns, settings.log)
    const from = scaled(settings.low ?? low, settings.log)
    const to = scaled(settings.high ?? high, settings.log)
    return Number.isFinite(from) && Number.isFinite(to) && to > from ? [from, to] : [0, 1]
  })
  const widest = Math.max(...ends.map(([low, high]) => high - low))
  return axes.map(({ settings }, i) => {
    const [low, high] = ends[i]
    return { low, high, settings, size: square ? ((high - low) / widest) * SIZE : SIZE * shape[i] }
  })
}

const power = (value: number) =>
  Math.abs(value) >= 1e5 || (value !== 0 && Math.abs(value) < 1e-3)
    ? value.toExponential(0) : String(Number(value.toPrecision(4)))

/** Round values to label, between two positions on the plot. */
export function ticks(scale: Scale, from: number, to: number, count = 6) {
  const ends = [from, to].map((position) => {
    const { low, high, size, settings } = scale
    const at = settings.reverse ? size - position : position
    return low + (at / size) * (high - low)
  })
  const [low, high] = [Math.min(...ends), Math.max(...ends)]
  const { log } = scale.settings
  const rough = (high - low) / count
  const magnitude = 10 ** Math.floor(Math.log10(rough))
  const ratio = rough / magnitude
  let step = (ratio < 1.5 ? 1 : ratio < 3.5 ? 2 : ratio < 7.5 ? 5 : 10) * magnitude
  if (log) step = Math.max(1, Math.round(step))
  const found = []
  for (let value = Math.ceil(low / step) * step; value <= high + step * 1e-6; value += step) {
    const real = log ? 10 ** value : Math.abs(value) < step * 1e-6 ? 0 : value
    found.push({ at: toPlot(scale, real), label: power(real) })
  }
  return found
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
  Bone: ['#101018', '#50506c', '#8fa7a7', '#d8e8e8'],
}
export const SERIES = [
  '#0072b2', '#d55e00', '#009e73', '#cc79a7', '#e69f00', '#56b4e9', '#7a5195', '#8c564b', '#5a7d2a', '#444444',
]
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

export function colourByRegion(values: Float32Array, model: Model, opacity: number): Uint8Array {
  const known = model.colours.map(hex)
  const colours = new Uint8Array(values.length * 4)
  for (let i = 0; i < values.length; i++) {
    const [r, g, b] = known[values[i] - 1] ?? [200, 200, 200]
    colours[4 * i] = r
    colours[4 * i + 1] = g
    colours[4 * i + 2] = b
    colours[4 * i + 3] = values[i] ? opacity : opacity / 2
  }
  return colours
}

export const rgba = (colour: string, opacity: number): [number, number, number, number] =>
  [...hex(colour), opacity]
