/** What to draw for the points that are loaded. */
import { useMemo } from 'react'
import type { Series } from '../PlotCanvas'
import { limitsConflict, makeScales, range, rgba, seriesColour, toPlot, unseenRows, withinLimits } from '../plotMath'
import { chosenSamples } from '../widgets'
import { coloursOf, colourLimits, drawCurves, heightsOf, inSlice, positionsOf } from './series'
import type { Appearance } from './useAppearance'
import { X, Y, Z, type Choices } from './useChoices'
import type { Item, Points } from './usePoints'
import { COLOUR, type Scaling } from './useScaling'
import type { Workspace } from './workspace'

export function usePlot(
  { project }: Workspace, choices: Choices, scaling: Scaling, appearance: Appearance, points: Points,
  box: { width: number; height: number },
) {
  const { draw } = choices.settings
  const { scales: axisSettings, slider } = scaling
  const { bars, percent, smoothness, map, size, opacity, noRegion, styles, order } = appearance
  const { loaded, items, axes, front } = points

  const in3d = axes.length === 3
  const curves = draw !== 'points' && !in3d
  /** Where the columns after those of the axes are. */
  const filterAt = axes.length
  const colourAt = axes.length + (loaded?.filterBy ? 1 : 0)
  const colourBy = curves ? '' : (loaded?.colour ?? '')
  const colourModel = colourBy.startsWith('label:') ? project.models.find((m) => `label:${m.name}` === colourBy) : undefined
  const square = !curves && scaling.isSquare(axes)
  const filterRange = useMemo(
    () => (loaded?.filterBy ? range(loaded.items.map((l) => l.columns[filterAt])) : [0, 1]),
    [loaded, filterAt],
  )

  // A square plot does not depend on the size of the box.
  const [width, height] = square ? [0, 0] : [box.width, box.height]
  const pointScales = useMemo(() => {
    const shape = in3d ? [1, 1, 0.6]
      : [1, box.width > 100 ? (box.height - 56) / (box.width - 84) : 0.7]
    return makeScales(
      axes.map((_, i) => ({ columns: (items ?? []).map((l) => l.columns[i]), settings: axisSettings[i] })),
      square, shape,
    )
  }, [loaded, axisSettings, square, in3d, width, height]) // eslint-disable-line react-hooks/exhaustive-deps

  const colourRange = useMemo((): [number, number] => {
    if (!colourBy || !items) return [0, 1]
    return colourLimits(items.filter((l) => !l.background).map((l) => l.columns[colourAt]), axisSettings[COLOUR])
  }, [items, colourBy, colourAt, axisSettings])

  const ordered = useMemo(() => {
    const place = (id: string) => (order.includes(id) ? order.indexOf(id) : order.length)
    return front.toSorted((a, b) => place(a.id) - place(b.id))
  }, [front, order])

  const inLimits = withinLimits(axisSettings[0])
  /** Whether a loaded point can be drawn. Histograms use only the horizontal axis, and both kinds of curve only
   * what is within its limits. */
  const hasPlace = (item: Item, at: number) => {
    const across = toPlot(pointScales[0], item.columns[0][at])
    if (curves) {
      return Number.isFinite(across) && !limitsConflict(axisSettings[0]) && inLimits(item.columns[0][at])
        && (draw === 'histogram' || Number.isFinite(item.columns[1][at]))
    }
    return Number.isFinite(across)
      && pointScales.every((scale, axis) => Number.isFinite(toPlot(scale, item.columns[axis][at])))
  }
  const colourOf = (item: Item) => styles[item.id]?.colour ?? seriesColour(front.indexOf(item))

  const { series, keptOf, shownCount, unseen } = useMemo(() => {
    const made: Series[] = []
    /** Which of the loaded points each drawn one is, or null when all of them are drawn. */
    const keptOf: Record<string, Uint32Array | null> = {}
    const across = pointScales.length
    /** Different cells drawn, and those with nowhere to go on these axes. */
    const counts = { shownCount: 0, unseen: 0 }
    const isNew = unseenRows(front)
    const onRaster = loaded?.data === 'raster' && axes[0] === X && axes[1] === Y
      && !pointScales[0].settings.log && !pointScales[1].settings.log
    for (const item of [...(items ?? []).filter((l) => l.background), ...ordered]) {
      const style = styles[item.id] ?? {}
      if (style.hidden) continue
      const kept = slider && Number.isFinite(slider.width) && loaded?.filterBy ? inSlice(item.columns[filterAt], slider) : null
      const positions = positionsOf(item.columns, kept, pointScales)
      if (!item.background) {
        for (let i = 0; i < positions.length / across; i++) {
          const at = kept ? kept[i] : i
          if (!isNew(item.sample, item.rows[at])) continue
          const placed = curves ? hasPlace(item, at)
            : Number.isFinite(positions[across * i] + positions[across * i + 1] + positions[across * i + across - 1])
          if (placed) counts.shownCount++
          else counts.unseen++
        }
      }
      const alpha = Math.round(255 * (style.opacity ?? opacity))
      const values = !item.background && colourBy && !style.plain ? item.columns[colourAt] : undefined
      keptOf[item.id] = kept
      // Samples can be scanned with different radii, so each has its own size.
      const radius = onRaster ? (chosenSamples(project, [item.sample])[0]?.raster?.radius ?? 0) : 0
      const scaled = radius > 0 && !style.size
      made.push({
        id: item.id, positions, scaled,
        colours: item.background ? [150, 150, 150, 50]
          : values ? coloursOf(values, kept, alpha, colourModel, colourRange, axisSettings[COLOUR], appearance)
            : rgba(colourOf(item), alpha),
        marker: item.background ? 'circle' : style.marker,
        size: scaled ? (0.28 * radius * pointScales[0].size) / (pointScales[0].high - pointScales[0].low) : style.size ?? size,
      })
    }
    return { series: made, keptOf, ...counts }
  }, [ // eslint-disable-line react-hooks/exhaustive-deps
    loaded, ordered, pointScales, styles, slider, colourBy, colourModel, map, colourRange, axisSettings, size, opacity,
    noRegion, project, draw,
  ])

  // Histograms and averages, worked out from the points that would be drawn.
  const { scales, lines } = useMemo(() => {
    if (!curves) return { scales: pointScales, lines: [] }
    const made = series.filter((s) => front.some((item) => item.id === s.id)).map((s) => {
      const item = front.find((l) => l.id === s.id)!
      const total = s.positions.length / 2
      // Exactly the points that are counted and saved as being on the plot.
      const used = Uint32Array.from({ length: total }, (_, i) => keptOf[s.id]?.[i] ?? i).filter((at) => hasPlace(item, at))
      return { id: s.id, colour: colourOf(item), values: heightsOf(item, used, total, draw, pointScales[0], appearance) }
    })
    return drawCurves(made, draw, pointScales, bars)
  }, [curves, draw, series, pointScales, bars, percent, smoothness]) // eslint-disable-line react-hooks/exhaustive-deps

  const titles = (loaded?.titles ?? []).slice(0, axes.length)
  if (curves) {
    titles[1] = draw === 'line' ? `Average ${titles[1]}`
      : percent ? '% of each series' : `Number of ${loaded?.data === 'cells' ? 'cells' : 'neighbourhoods'}`
  }
  const visible = ordered.filter((l) => !styles[l.id]?.hidden)
  const listed = visible.filter((l) => !colourBy || styles[l.id]?.plain)

  return {
    in3d, curves, scales, titles, series, keptOf, lines, shownCount, unseen, hasPlace,
    /** What the slice is of, and its lowest and highest values. */
    filterBy: loaded?.filterBy, filterRange,
    /** The series from back to front, and those that are not hidden. */
    ordered, visible, colourOf,
    /** What the points are coloured by, and where that column is. The model is there for regions and clusters. */
    colourBy, colourAt, colourModel, colourTitle: loaded?.titles[colourAt] ?? '',
    colourLimits: colourRange.map((v) => String(Number(v.toPrecision(3)))),
    legend: colourBy || visible.length > 1 ? listed.map((l) => ({ name: l.name, colour: colourOf(l) })) : [],
    /** Positions on the plot for points in the units of the data. */
    show: (points: number[][]) =>
      points.map((p) => scales.map((scale, i) => (i < p.length ? toPlot(scale, p[i]) : 0))),
    /** Whether the plot is a picture of the tissue. */
    onTissue: axes[0] === X && axes[1] === Y && (!in3d || axes[2] === Z) && !curves,
    /** Whether something with its own axes can be shown on these. */
    fits: (own: string[]) => own.every((a) => axes.includes(`channel:${a}`)),
  }
}
export type Plot = ReturnType<typeof usePlot>
