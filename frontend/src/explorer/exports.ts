/** What goes in the pictures and CSV files that people save. */
import type { Project } from '../api'
import { COLOUR_MAPS } from '../plotMath'
import type { Key } from '../saving'
import { chosenSamples } from '../widgets'
import type { Appearance } from './useAppearance'
import { DENSITY, type Choices } from './useChoices'
import type { Plot } from './usePlot'
import type { Item, Loaded } from './usePoints'

/** The legend of a picture, with anything people should know about the samples. */
export function pictureKey({ samples }: Choices, plot: Plot, { map, noRegion }: Appearance, flipped: boolean): Key {
  const { colourBy, colourModel, colourTitle, colourLimits: [low, high], legend } = plot
  const colours = flipped ? COLOUR_MAPS[map].toReversed() : COLOUR_MAPS[map]
  const regions = colourModel
    ? [...colourModel.names.map((name, i) => ({ name, colour: colourModel.colours[i] })), { name: 'None', colour: noRegion }] : []
  const notes = samples.flatMap((s) => s.always).flatMap((text) => text.match(/.{1,60}(\s|$)/g) ?? [])
  return {
    ...(colourBy && !colourModel && { bar: { title: colourTitle, low, high, colours } }),
    items: [...regions, ...legend, ...notes.map((name) => ({ name, colour: '' }))],
  }
}

const quote = (text: string) => (/[",\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text)

/** What is on the plot with each cell once, or everything behind each series. */
export type Rows = 'plotted' | 'rows'
export function csvOf(which: Rows, project: Project, { samples }: Choices, loaded: Loaded, plot: Plot): string {
  const { visible, keptOf, hasPlace } = plot
  const once = which === 'plotted'
  const lines = ['']
  /** Each series has its own ranking, so a cell in several has no single density. */
  const ranked = loaded.colour === DENSITY ? plot.colourAt : -1
  let blank = false
  const checks = samples.some((s) => s.always.length)
  const write = (series: string, item: Item, at: number, several = false) => lines.push([
    quote(series), item.rows[at] + 1,
    ...item.columns.map((c, i) => (Number.isFinite(c[at]) && !(several && i === ranked) ? c[at] : '')),
    ...(once ? [] : [hasPlace(item, at) ? 'Yes' : 'No']),
    ...(checks ? [quote(chosenSamples(project, [item.sample]).flatMap((s) => s.always).join('; '))] : []),
  ].join(','))
  for (const sample of new Set(visible.map((l) => l.sample))) {
    const own = visible.filter((l) => l.sample === sample)
    // Which line each cell went on, so that one in several series gets all of their names.
    const found = new Map<number, { names: string[]; item: Item; at: number }>()
    for (const item of own) {
      const kept = keptOf[item.id]
      const n = kept?.length ?? item.rows.length
      for (let i = 0; i < n; i++) {
        const at = kept ? kept[i] : i
        if (!once) write(item.name, item, at)
        else if (!hasPlace(item, at)) continue
        else if (own.length === 1) write(item.name, item, at)
        else found.set(item.rows[at], { names: [...(found.get(item.rows[at])?.names ?? []), item.name], item, at })
      }
    }
    for (const { names: series, item, at } of found.values()) {
      write(series.join('; '), item, at, series.length > 1)
      blank ||= series.length > 1 && ranked >= 0
    }
  }
  const named = loaded.titles.map((title, i) =>
    (blank && i === ranked ? `${title} (blank for cells in several series, which have one in each)` : title))
  lines[0] = ['Series', 'Row in sample', ...named, ...(once ? [] : ['On the plot']), ...(checks ? ['Check'] : [])].map(quote).join(',')
  return lines.join('\n')
}
