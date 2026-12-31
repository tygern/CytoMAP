/** The scale of each axis and of the colours, and the slice: numbers that belong to one column. */
import { useState } from 'react'
import type { Project } from '../api'
import { plainAxis, type AxisSettings } from '../plotMath'
import { meaningOf, sameNumbers, type Meaning } from '../widgets'
import { X, Y, Z, type Choices } from './useChoices'

/** Where the scale of the colours is, after those of the axes. */
export const COLOUR = 3
export const NO_LIMITS = { low: null, high: null }
export const scaleName = (i: number) => (i === COLOUR ? 'Colour' : ['Horizontal', 'Vertical', 'Depth'][i])
const limited = ({ low, high }: AxisSettings) => low !== null || high !== null
const spaceOf = (axes: string[]) => (axes.every((id) => [X, Y, Z].includes(id)) ? 'positions' : 'others')

export function useScaling(project: Project, { settings: { draw, in3d, meaning, regions }, set, names, region, axes }: Choices) {
  const [scales, setScales] = useState<AxisSettings[]>([plainAxis, plainAxis, plainAxis, plainAxis])
  /** Positions start with the same scale on each axis, and anything else does not. */
  const [squares, setSquares] = useState({ positions: true, others: false })
  /** With what its numbers stood for. See `meaningOf`. */
  const [slider, setSlider] = useState<{ middle: number; width: number; meaning: Meaning } | null>(null)
  /** Text in the number boxes that is not a number. */
  const [drafts] = useState(() => new Map<string, string>())

  const change = (i: number, next: Partial<AxisSettings>) =>
    setScales((all) => all.map((a, j) => (j === i ? { ...a, ...next } : a)))
  const columns = [names.x, names.y, names.z, names.colour]
  /** The scales that can be set now. Histograms make their own vertical one. */
  const flat = draw !== 'points' && !in3d
  const colourLimits = !flat && names.colour !== '' && !project.models.some((m) => names.colour === `label:${m.name}`)
  const inUse = [...axes.keys(), ...(colourLimits ? [COLOUR] : [])].filter((i) => i !== 1 || !flat || draw === 'line')

  /** Numbers that were chosen for something else, such as regions that have changed since. */
  const doubtful = [
    ...(region ? [{
      what: 'regions to plot', column: `label:${region.model}`, meaning,
      keep: (now: Meaning) => set({ meaning: now, regions: regions.filter((r) => r <= now.names.length) }),
      clear: () => set({ regions: [] }),
    }] : []),
    ...inUse.filter((i) => limited(scales[i])).map((i) => ({
      what: `${scaleName(i).toLowerCase()} limits`, column: columns[i], meaning: scales[i].meaning,
      keep: (now: Meaning) => change(i, { meaning: now }), clear: () => change(i, NO_LIMITS),
    })),
    ...(slider && names.filterBy ? [{
      what: 'slice', column: names.filterBy, meaning: slider.meaning,
      keep: (now: Meaning) => setSlider((old) => old && { ...old, meaning: now }), clear: () => setSlider(null),
    }] : []),
  ].filter((numbers) => !sameNumbers(numbers.meaning, meaningOf(numbers.column, project.models)))

  return {
    scales, setScales, change, slider, setSlider, drafts, inUse, doubtful,
    /** Change a scale by hand. Its first limit decides what its numbers stand for. */
    choose: (i: number, next: Partial<AxisSettings>) => setScales((all) => all.map((a, j) =>
      (j === i ? { ...a, ...next, meaning: limited(a) ? a.meaning : meaningOf(columns[i], project.models) } : a))),
    /** Why it is not clear what to plot. */
    unsure: doubtful.length
      ? `The ${doubtful.map(({ what }) => what).join(' and ')} may now mean something else. Check them beside the plot.` : '',
    /** Boxes whose text is not a number, so the plot does not show what was meant. */
    unreadable: [
      ...inUse.flatMap((i) => [
        ...(Number.isNaN(scales[i].low) ? [`${scaleName(i)} from`] : []),
        ...(Number.isNaN(scales[i].high) ? [`${scaleName(i)} to`] : []),
      ]),
      ...(names.filterBy && Number.isNaN(slider?.width) ? ['Thickness of the slice'] : []),
    ],
    isSquare: (shown: string[]) => squares[spaceOf(shown)],
    setSquare: (on: boolean) => setSquares((all) => ({ ...all, [spaceOf(axes)]: on })),
  }
}
export type Scaling = ReturnType<typeof useScaling>
