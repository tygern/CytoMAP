import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import {
  ApiError, describeError, editSurface, fetchPoints, fetchProject, fetchSurface, previewGate, removeDrawing, removeGate, renameGate, saveDrawing,
  saveGate, type Column, type DataType, type Gate, type Point, type Project, type Sample,
} from './api'
import { differences, edit as submit, Outdated, type Care } from './edits'
import { ColumnPicker, GateMenu, SaveDialog, SpotsDialog, spotsDraft, type SpotsDraft } from './ExplorerParts'
import { ImagePanel, type ImageLayer } from './ImagePanel'
import { useLook } from './look'
import { MARKERS, PlotCanvas, type Marker, type Outline, type Series, type Shape } from './PlotCanvas'
import {
  averageAlong, colourByRegion, colourByValue, COLOUR_MAPS, countAlong, curvedPieces, fromPlot, gradient, insideOutline, limitsConflict,
  makeScales, plainAxis, range, rgba, seriesColour, toPlot, unseenRows, withinLimits, type AxisSettings, type Scale,
} from './plotMath'
import { PICTURES, savePicture, saveText, type Key, type PictureKind } from './saving'
import { sharedDeck } from './SharedDrawing'
import {
  CheckList, chosenSamples, ColourInput, columnOf, holding, key, meaningOf, mixedNote, NumberInput, outdatedNote, readNumber, NumbersChanged, sameNumbers, type Meaning,
  SavedInput, shared, titleOf, Toggle,
} from './widgets'

type SurfaceShape = Awaited<ReturnType<typeof fetchSurface>>
const DENSITY = 'density:'
const [X, Y, Z] = ['channel:X', 'channel:Y', 'channel:Z']
const OUTLINE_COLOUR = '#cc3311'
/** The most regions or series to list beside the plot. */
const LISTED = 60
const KINDS: { id: DataType; label: string }[] = [
  { id: 'cells', label: 'Cells' },
  { id: 'raster', label: 'Raster neighbourhoods' },
  { id: 'cell', label: 'Cell centred neighbourhoods' },
]
type Tool = 'polygon' | 'rectangle' | 'spots' | 'outlines'
type Draw = 'points' | 'histogram' | 'line'
interface Style {
  hidden?: boolean
  colour?: string
  size?: number
  marker?: Marker
  opacity?: number
  /** Use the series colour even when colouring by something. */
  plain?: boolean
}
interface Item {
  id: string
  name: string
  sample: number
  /** Which rows of the sample these are. */
  rows: Uint32Array
  columns: Float32Array[]
  background: boolean
}
/** What a gate or drawing in progress was started on. Its corners mean nothing anywhere else. */
interface Edit {
  samples: number[]
  data: DataType
  x: string
  y: string
  what: string
  /** The newest workspace that it is known to suit. */
  seen: Project
  /** The points it was last shown over. */
  over: Item[] | null
  /** The saved gate or drawing being adjusted, as it was. */
  saved: string
}
/** Points, and what they were loaded for. The choices may have changed since. */
interface Loaded {
  request: string
  data: DataType
  axes: string[]
  filterBy: string
  colour: string
  /** What each column is called. */
  titles: string[]
  items: Item[]
}
/** Columns are written "kind:name", since different kinds can share a name. */
interface Settings {
  samples: number[]
  data: DataType
  types: string[]
  model: string
  regions: number[]
  /** What the numbers of the regions stood for when they were chosen. */
  meaning?: Meaning
  x: string
  y: string
  z: string
  in3d: boolean
  colour: string
  filterBy: string
}

interface Props {
  project: Project
  onProject: (project: Project) => void
  onError: (message: string | null) => void
  /** Whether this plot's tab is the one on screen. */
  showing: boolean
  /** Spots being typed. */
  spots: SpotsDraft | null
  onSpots: (next: (draft: SpotsDraft | null) => SpotsDraft | null) => void
}

/** A plot of cells or neighbourhoods, with its own choice of samples and axes. */
export function Explorer({ project, onProject, onError, showing, spots, onSpots }: Props) {
  const [settings, setSettings] = useState<Settings>(() => ({
    samples: [project.samples[0].id], data: 'cells', types: [], model: '', regions: [],
    x: X, y: Y, z: Z, in3d: false, colour: '', filterBy: '',
  }))
  const [loaded, setLoaded] = useState<Loaded | null>(null)
  const [failure, setFailure] = useState<{ request: string; message: string } | null>(null)
  const [attempt, setAttempt] = useState(0)
  const [axisSettings, setAxisSettings] = useState<AxisSettings[]>([plainAxis, plainAxis, plainAxis, plainAxis])
  /** Positions start with the same scale on each axis, and anything else does not. */
  const [squares, setSquares] = useState({ positions: true, others: false })
  const [draw, setDraw] = useState<Draw>('points')
  const [bars, setBars] = useState(60)
  const [percent, setPercent] = useState(false)
  const [smoothness, setSmoothness] = useState(0.03)
  const theme = useLook().theme
  const [darkChoice, setDark] = useState<boolean | null>(null)
  const dark = darkChoice ?? theme === 'Dark'
  const [grey, setGrey] = useState(true)
  const [map, setMap] = useState('Rainbow')
  const [size, setSize] = useState(1.5)
  const [opacity, setOpacity] = useState(0.6)
  const [noRegion, setNoRegion] = useState('#c8c8c8')
  const [angles, setAngles] = useState<[number, number]>([-37, 30])
  const [styles, setStyles] = useState<Record<string, Style>>({})
  const [order, setOrder] = useState<string[]>([])
  /** With what its numbers stood for. See `meaningOf`. */
  const [slider, setSlider] = useState<{ middle: number; width: number; meaning: Meaning } | null>(null)
  /** Text in the number boxes that is not a number. */
  const [drafts] = useState(() => new Map<string, string>())
  const [tool, setTool] = useState<Tool | null>(null)
  const [vertices, setVertices] = useState<Point[]>([])
  const [parts, setParts] = useState<Point[][]>([])
  const [edit, setEdit] = useState<Edit | null>(null)
  /** The cell type being adjusted. */
  const [editing, setEditing] = useState<string[] | null>(null)
  /** The saved outlines being adjusted. */
  const [redrawing, setRedrawing] = useState<string | null>(null)
  /** The name last given to an outline that is not saved yet. */
  const [naming, setNaming] = useState('')
  const [saving, setSaving] = useState(false)
  const [count, setCount] = useState<{ question: string; answer: { inside: number; total: number } | string } | null>(null)
  /** The chosen point, and its place among everything that was loaded. */
  const [picked, setPicked] = useState<{ series: string; at: number } | null>(null)
  const [surfaces, setSurfaces] = useState<string[]>([])
  const [shapes, setShapes] = useState<Record<string, SurfaceShape & { revision: number }>>({})
  const [drawings, setDrawings] = useState<string[]>([])
  const [lost, setLost] = useState('')
  const [image, setImage] = useState<ImageLayer | null>(null)
  const [imageWaiting, setImageWaiting] = useState(false)
  const [box, setBox] = useState({ width: 0, height: 0 })
  const holder = useRef<HTMLDivElement>(null)
  const axes = useRef<SVGSVGElement>(null)

  useLayoutEffect(() => {
    const element = holder.current!
    const watcher = new ResizeObserver(() =>
      // A hidden tab has no size. Keep the last one, so that coming back changes nothing.
      element.clientWidth && setBox({ width: element.clientWidth, height: element.clientHeight }))
    watcher.observe(element)
    return () => watcher.disconnect()
  }, [])

  // Samples, channels and cell types can disappear, so use only the choices that still exist.
  const samples = useMemo(() => {
    const found = chosenSamples(project, settings.samples)
    return found.length ? found : project.samples.slice(0, 1)
  }, [project, settings.samples])
  const data: DataType = shared(samples, settings.data).ready ? settings.data : 'cells'
  const available = useMemo(() => shared(samples, data), [samples, data])
  const typeNames = available.gates.map(key)
  const columns = new Set([
    ...available.channels.map((c) => `channel:${c}`), ...available.labels.map((l) => `label:${l}`),
    ...typeNames.map((t) => `gate:${t}`),
  ])
  const pick = (id: string, other: string) => (columns.has(id) ? id : other)
  const names = {
    x: pick(settings.x, X), y: pick(settings.y, Y), z: pick(settings.z, Z),
    colour: settings.colour === DENSITY ? DENSITY : pick(settings.colour, ''),
    filterBy: pick(settings.filterBy, ''),
  }
  const types = settings.types.filter((t) => typeNames.includes(t))
  const model = project.models.find((m) => m.name === settings.model && available.labels.includes(m.name))
  const { regions } = settings
  const region = model && regions.length ? { model: model.name, regions } : null
  const set = (change: Partial<Settings>) => setSettings((old) => ({ ...old, ...change }))
  const wantedAxes = settings.in3d ? [names.x, names.y, names.z] : [names.x, names.y]
  /** The scales that can be set now. Histograms make their own vertical one. */
  const flat = draw !== 'points' && !settings.in3d
  const colourLimits = !flat && names.colour !== '' && !project.models.some((m) => names.colour === `label:${m.name}`)
  const scaled = [...wantedAxes.keys(), ...(colourLimits ? [3] : [])].filter((i) => i !== 1 || !flat || draw === 'line')
  const scaleName = (i: number) => (i === 3 ? 'Colour' : ['Horizontal', 'Vertical', 'Depth'][i])
  const scaleColumns = [names.x, names.y, names.z, names.colour]
  const limited = ({ low, high }: AxisSettings) => low !== null || high !== null
  /** Numbers that were chosen for something else, such as regions that have changed since. */
  const doubtful = [
    ...(region ? [{
      what: 'regions to plot', column: `label:${region.model}`, meaning: settings.meaning,
      keep: (meaning: Meaning) => set({ meaning, regions: regions.filter((r) => r <= meaning.names.length) }), clear: () => set({ regions: [] }),
    }] : []),
    ...scaled.filter((i) => limited(axisSettings[i])).map((i) => ({
      what: `${scaleName(i).toLowerCase()} limits`, column: scaleColumns[i], meaning: axisSettings[i].meaning,
      keep: (meaning: Meaning) => setAxisSettings((all) => all.map((a, j) => (j === i ? { ...a, meaning } : a))),
      clear: () => setAxisSettings((all) => all.map((a, j) => (j === i ? { ...a, low: null, high: null } : a))),
    })),
    ...(slider && names.filterBy ? [{
      what: 'slice', column: names.filterBy, meaning: slider.meaning,
      keep: (meaning: Meaning) => setSlider((old) => old && { ...old, meaning }), clear: () => setSlider(null),
    }] : []),
  ].filter(({ column, meaning }) => !sameNumbers(meaning, meaningOf(column, project.models)))
  /** Why it is not clear what to plot. */
  const unsure = doubtful.length ? `The ${doubtful.map(({ what }) => what).join(' and ')} may now mean something else. Check them beside the plot.` : ''
  const narrowed = types.length > 0 || region !== null

  const wanted = {
    data, axes: wantedAxes, filterBy: names.filterBy, colour: names.colour, region, types,
    samples: samples.map((s) => [s.id, s.name]), grey: grey && narrowed, revision: project.revision, unsure,
  }
  const request = JSON.stringify(wanted)

  /** If somebody has changed something that this page has not heard of, show how things are now. */
  const caughtUp = async (reason: unknown): Promise<boolean> => {
    if (!(reason instanceof ApiError && reason.stale)) return false
    try {
      onProject(await fetchProject())
      return true
    } catch { return false }
  }

  useEffect(() => {
    const abort = new AbortController()
    const load = async () => {
      if (unsure) throw new Error(unsure)
      // Density describes the columns before it, so ask for it only with the axes.
      const plain = names.colour && names.colour !== DENSITY ? [names.colour] : []
      const asked = [...wantedAxes, ...(names.filterBy ? [names.filterBy] : []), ...plain]
      const refs = (ids: string[]): Column[] => ids.map(columnOf)
      const paths = types.map((t) => available.gates.find((g) => key(g) === t)!)
      const items = await Promise.all(samples.flatMap((s) => [
        ...(wanted.grey ? [{ id: `${s.id}//others`, name: `${s.name}, others`, gate: null, background: true }] : []),
        ...(types.length ? types : ['']).map((type, i) => ({
          id: `${s.id}/${type}`, name: `${s.name}${type && `, ${type}`}`, gate: paths[i] ?? null, background: false,
        })),
      ].map(async ({ gate, ...item }) => {
        const body = { data, gate, region: item.background ? null : region, revision: project.revision }
        const [found, density] = await Promise.all([
          fetchPoints(s.id, { ...body, columns: refs(asked) }, abort.signal),
          names.colour === DENSITY && !item.background
            ? fetchPoints(s.id, { ...body, columns: refs([...wantedAxes, DENSITY]) }, abort.signal) : null,
        ])
        return {
          ...item, sample: s.id, rows: found.rows,
          columns: [...found.columns, ...(density?.columns.slice(wantedAxes.length) ?? [])],
        }
      })))
      if (abort.signal.aborted) return
      setLoaded({
        request, data, axes: wantedAxes, filterBy: names.filterBy, colour: names.colour,
        titles: [
          // Say so wherever the title goes, such as in saved files.
          ...asked.map((id) => `${titleOf(id, available)}${samples.some((s) => unsureOf(s, id)) ? ' (undefined values may have been counted as 0 or 1)' : ''}`),
          // Each series is ranked on its own, so the same place can have a different rank in each.
          ...(names.colour === DENSITY ? [`Density, as a percentile within each sample${types.length ? ' and cell type' : ''}`] : []),
        ],
        items,
      })
      setFailure(null)
      setPicked(null)
    }
    load().catch(async (reason) => {
      if (abort.signal.aborted || await caughtUp(reason)) return
      setFailure({ request, message: describeError(reason) })
    })
    return () => abort.abort()
  }, [request, attempt]) // eslint-disable-line react-hooks/exhaustive-deps

  // Neighbourhoods cannot be counted while an analysis is running, so try again when it ends.
  const job = project.job?.id
  useEffect(() => { if (job === undefined && failure) setAttempt((n) => n + 1) }, [job]) // eslint-disable-line react-hooks/exhaustive-deps

  // Keep showing the old points, with their own names, until new ones arrive. Taking the plot away in
  // between would make the browser start its graphics again, which is slow and does not work everywhere.
  const complete = loaded?.items ?? null
  const shownAxes = loaded?.axes ?? wantedAxes
  const failed = failure?.request === request ? failure.message : null
  /** Whether the picture shows what the controls say. Until then nothing can be drawn, picked or saved. */
  const ready = loaded?.request === request
  /** Whether the axes on screen are the ones that were chosen. */
  const settled = loaded !== null && loaded.data === data && shownAxes.join('\n') === wantedAxes.join('\n')
  const in3d = shownAxes.length === 3
  const curves = draw !== 'points' && !in3d
  const filterAt = shownAxes.length
  const colourAt = shownAxes.length + (loaded?.filterBy ? 1 : 0)
  const colourBy = curves ? '' : (loaded?.colour ?? '')
  const colourModel = colourBy.startsWith('label:') ? project.models.find((m) => `label:${m.name}` === colourBy) : undefined
  const spaceKind = (ids: string[]) => (ids.every((id) => [X, Y, Z].includes(id)) ? 'positions' : 'others')
  const square = !curves && squares[spaceKind(shownAxes)]
  const filterRange = useMemo(
    () => (loaded?.filterBy ? range(loaded.items.map((l) => l.columns[filterAt])) : [0, 1]),
    [loaded, filterAt],
  )

  const pointScales = useMemo(() => {
    const shape = in3d ? [1, 1, 0.6]
      : [1, box.width > 100 ? (box.height - 56) / (box.width - 84) : 0.7]
    return makeScales(
      shownAxes.map((_, i) => ({ columns: (complete ?? []).map((l) => l.columns[i]), settings: axisSettings[i] })),
      square, shape,
    )
  }, [loaded, axisSettings, square, in3d, square ? 0 : box.width, square ? 0 : box.height]) // eslint-disable-line react-hooks/exhaustive-deps

  const colourRange = useMemo((): [number, number] => {
    if (!colourBy || !complete) return [0, 1]
    const { log, low, high } = axisSettings[3]
    const found = range(complete.filter((l) => !l.background).map((l) => l.columns[colourAt]), log)
    const usable = (limit: number | null, other: number) => (limit === null || Number.isNaN(limit) || (log && limit <= 0) ? other : limit)
    if (limitsConflict(axisSettings[3])) return found
    return [usable(low, found[0]), usable(high, found[1])]
  }, [complete, colourBy, colourAt, axisSettings])

  const front = useMemo(() => (complete ?? []).filter((l) => !l.background), [complete])
  const ordered = useMemo(() => {
    const place = (id: string) => (order.includes(id) ? order.indexOf(id) : order.length)
    return front.toSorted((a, b) => place(a.id) - place(b.id))
  }, [front, order])
  /** Whether a loaded point can be drawn. Histograms use only the horizontal axis, and both kinds of curve only
   * what is within its limits. */
  const inLimits = withinLimits(axisSettings[0])
  const hasPlace = (item: Item, at: number) => {
    const across = toPlot(pointScales[0], item.columns[0][at])
    if (curves) {
      return Number.isFinite(across) && !limitsConflict(axisSettings[0]) && inLimits(item.columns[0][at]) && (draw === 'histogram' || Number.isFinite(item.columns[1][at]))
    }
    return Number.isFinite(across) && pointScales.every((scale, axis) => Number.isFinite(toPlot(scale, item.columns[axis][at])))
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
    const onRaster = loaded?.data === 'raster' && shownAxes[0] === X && shownAxes[1] === Y
      && !pointScales[0].settings.log && !pointScales[1].settings.log
    for (const item of [...(complete ?? []).filter((l) => l.background), ...ordered]) {
      const style = styles[item.id] ?? {}
      const found = item.columns
      if (style.hidden) continue
      let kept: Uint32Array | null = null
      if (slider && Number.isFinite(slider.width) && loaded?.filterBy) {
        const [low, high] = [slider.middle - slider.width / 2, slider.middle + slider.width / 2]
        // The points have less precision than the limits, so round those to match.
        const [from, to] = [Math.fround(low), Math.fround(high)]
        kept = Uint32Array.from(found[filterAt].keys()).filter((i) => found[filterAt][i] >= from && found[filterAt][i] <= to)
      }
      const length = kept?.length ?? found[0].length
      const positions = new Float32Array(length * across)
      pointScales.forEach((scale, axis) => {
        for (let i = 0; i < length; i++) positions[across * i + axis] = toPlot(scale, found[axis][kept ? kept[i] : i])
      })
      if (!item.background) {
        for (let i = 0; i < length; i++) {
          const at = kept ? kept[i] : i
          if (!isNew(item.sample, item.rows[at])) continue
          const placed = curves ? hasPlace(item, at)
            : Number.isFinite(positions[across * i] + positions[across * i + 1] + positions[across * i + across - 1])
          if (placed) counts.shownCount++
          else counts.unseen++
        }
      }
      const alpha = Math.round(255 * (style.opacity ?? opacity))
      const values = !item.background && colourBy && !style.plain ? found[colourAt] : undefined
      let colours: Series['colours'] = item.background
        ? [150, 150, 150, 50] : rgba(style.colour ?? seriesColour(front.indexOf(item)), alpha)
      if (values) {
        const own = kept ? kept.reduce((all, row, i) => { all[i] = values[row]; return all }, new Float32Array(length)) : values
        colours = colourModel
          ? colourByRegion(own, colourModel, alpha, noRegion)
          : colourByValue(own, map, colourRange, axisSettings[3].log, axisSettings[3].reverse, alpha)
      }
      keptOf[item.id] = kept
      // Samples can be scanned with different radii, so each has its own size.
      const radius = onRaster ? (chosenSamples(project, [item.sample])[0]?.raster?.radius ?? 0) : 0
      const scaled = radius > 0 && !style.size
      made.push({
        id: item.id, positions, colours, marker: item.background ? 'circle' : style.marker, scaled,
        size: scaled ? (0.28 * radius * pointScales[0].size) / (pointScales[0].high - pointScales[0].low) : style.size ?? size,
      })
    }
    return { series: made, keptOf, ...counts }
  }, [loaded, ordered, pointScales, styles, slider, colourBy, colourModel, map, colourRange, axisSettings, size, opacity, noRegion, project, draw]) // eslint-disable-line react-hooks/exhaustive-deps

  // Histograms and averages, worked out from the points that would be drawn.
  const { scales, lines } = useMemo((): { scales: Scale[]; lines: Outline[] } => {
    if (!curves) return { scales: pointScales, lines: [] }
    const [along, up] = pointScales
    const made = series.filter((s) => front.some((item) => item.id === s.id)).map((s) => {
      const item = front.find((l) => l.id === s.id)!
      const total = s.positions.length / 2
      // Exactly the points that are counted and saved as being on the plot.
      const used = Uint32Array.from({ length: total }, (_, i) => keptOf[s.id]?.[i] ?? i).filter((at) => hasPlace(item, at))
      const [across, heights] = [0, 1].map((axis) => Float32Array.from(used, (at) => item.columns[axis][at]))
      const values = draw === 'histogram' ? countAlong(along, across, bars) : averageAlong(along, across, heights, smoothness)
      return { id: s.id, colour: colourOf(item), values: draw === 'histogram' && percent ? values.map((v) => (100 * v) / (total || 1)) : values }
    })
    const settings = draw === 'histogram' ? { ...plainAxis, low: 0 } : up.settings
    const [height] = makeScales([{ columns: made.map((m) => m.values), settings }], false, [up.size / 1000])
    return {
      scales: [along, height],
      lines: made.flatMap(({ id, colour, values }): Outline[] => {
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
        return pieces.filter((p) => p.length > 1).map((points, i) => ({ id: `curve-${id}-${i}`, colour, points, kind: 'line' as const }))
      }),
    }
  }, [curves, draw, series, pointScales, bars, percent, smoothness]) // eslint-disable-line react-hooks/exhaustive-deps
  const titles = (loaded?.titles ?? []).slice(0, shownAxes.length)
  if (curves) titles[1] = draw === 'line' ? `Average ${titles[1]}` : percent ? '% of each series' : `Number of ${loaded?.data === 'cells' ? 'cells' : 'neighbourhoods'}`

  // Surfaces
  const surfaceNames = [...new Set(samples.flatMap((s) => s.surfaces.map((x) => x.name)))]
  const surfaceColour = (name: string) =>
    samples.flatMap((s) => s.surfaces).find((x) => x.name === name)?.colour || seriesColour(surfaceNames.indexOf(name) + 1)
  const wantedSurfaces = samples.flatMap((s) => s.surfaces.filter((x) => surfaces.includes(x.name)).map((x) => ({
    id: `${s.id}/${x.name}`, sample: s.id, name: x.name, axes: x.axes, colour: surfaceColour(x.name), opacity: x.opacity,
  })))
  const missing = wantedSurfaces.filter((s) => shapes[s.id]?.revision !== project.revision)
  const missed = missing.length ? JSON.stringify([missing.map((m) => m.id), project.revision]) : ''
  useEffect(() => {
    if (!missing.length) return
    let current = true
    const { revision } = project
    Promise.all(missing.map(async ({ id, sample, name }) => [id, { ...await fetchSurface(sample, name, revision), revision }] as const)).then(
      (found) => { if (current) setShapes((all) => ({ ...all, ...Object.fromEntries(found) })) },
      async (reason) => {
        if (!current || await caughtUp(reason)) return
        // An old shape would be worse than none.
        setShapes((all) => Object.fromEntries(Object.entries(all).filter(([id]) => !missing.some((m) => m.id === id))))
        setLost(missed)
        onError(describeError(reason))
      },
    )
    return () => { current = false }
  }, [missed]) // eslint-disable-line react-hooks/exhaustive-deps
  const placed = (own: string[]) => own.every((a) => shownAxes.includes(`channel:${a}`))
  const drawnShapes: Shape[] = useMemo(() => {
    if (curves) return []
    return wantedSurfaces.flatMap(({ id, colour, opacity: strength }) => {
      const shape = shapes[id]
      if (!shape || !placed(shape.axes)) return []
      const at = shownAxes.map((a) => shape.axes.findIndex((own) => `channel:${own}` === a))
      const corners = shape.points.map((p) => at.map((from, j) => (from < 0 ? 0 : toPlot(scales[j], p[from]))))
      const faces = shape.faces.filter((face) => face.every((i) => corners[i].every(Number.isFinite)))
      return [{ id: `surface-${id}`, corners, faces, colour, opacity: strength }]
    })
  }, [JSON.stringify(wantedSurfaces), shapes, scales, shownAxes.join('\n'), curves]) // eslint-disable-line react-hooks/exhaustive-deps

  // Gates and drawings are kept in the units of the data, so that they survive a change of scale.
  const show = (points: number[][]) => points.map((p) => scales.map((scale, i) => (i < p.length ? toPlot(scale, p[i]) : 0)))
  const onTissue = shownAxes[0] === X && shownAxes[1] === Y && (!in3d || shownAxes[2] === Z) && !curves
  // Drawings are straight on the tissue, and so curved when an axis is logarithmic.
  const bent = scales.slice(0, 2).some((s) => s.settings.log)
  const outlines: Outline[] = [
    ...lines,
    ...(onTissue ? drawings.filter((d) => project.drawings[d] && d !== redrawing) : []).flatMap((name) =>
      project.drawings[name]!.parts.flatMap((part, i): Outline[] => {
        const id = `drawing-${name}-${i}`
        const colour = project.drawings[name]!.colour || OUTLINE_COLOUR
        if (project.drawings[name]!.kind === 'spots')
          return [{ id, colour, kind: 'dots', points: show(part).filter((point) => point.every(Number.isFinite)) }]
        if (!bent) return [{ id, colour, points: show(part) }]
        return curvedPieces(part, scales.slice(0, 2)).map((points, j) => ({
          id: `${id}-${j}`, colour, kind: 'line', points: points.map((p) => (in3d ? [...p, 0] : p)),
        }))
      })),
    ...parts.map((part, i) => ({ id: `part-${i}`, points: show(part), colour: OUTLINE_COLOUR })),
  ]

  const stop = () => {
    setTool(null); setVertices([]); setParts([]); setEdit(null); setEditing(null); setRedrawing(null); setSaving(false); setNaming('')
  }
  // Their order makes no difference to what is drawn on them.
  const ids = samples.map((s) => s.id).toSorted((a, b) => a - b)
  const bind = (what: string, [x, y] = [names.x, names.y], change: Partial<Edit> = {}) =>
    setEdit({ samples: ids, data, x, y, seen: project, what, over: null, saved: '', ...change })
  /** Distances are measured in straight lines, so a drawing for them needs plain axes to look right. */
  const drawOnTissue = () => {
    set({ x: X, y: Y, in3d: false })
    setDraw('points')
    setAxisSettings((all) => all.map((a, i) => (
      i > 1 ? a : { ...a, log: false, ...([names.x, names.y][i] !== [X, Y][i] && { low: null, high: null }) })))
  }
  const begin = (next: Tool) => {
    stop()
    setTool(next)
    if (next === 'spots' || next === 'outlines') {
      drawOnTissue()
      bind('drawing', [X, Y])
    } else {
      setDraw('points')
      set({ in3d: false })
      bind('drawing')
    }
  }
  const moved = !edit ? null
    : edit.samples.join() !== ids.join() || edit.data !== data ? 'the samples on the plot changed'
      : edit.x !== names.x || edit.y !== names.y || settings.in3d || draw !== 'points' ? 'the axes changed'
        : editing && savedGate(samples, editing) !== edit.saved ? `${editing.at(-1)} changed`
          : redrawing && savedDrawing(project, redrawing) !== edit.saved ? `${redrawing} changed`
            // Other changes do not matter, as long as the same cells arrive in the same places.
            : ready && edit.seen !== project && edit.over && !samePlaces(edit.over, front) ? 'the cells on the plot changed' : null
  // Before anything is shown, so that nothing can be saved in between.
  useLayoutEffect(() => {
    if (moved) {
      onError(`CytoMAP stopped ${edit!.what}, because ${moved}. Nothing was saved.`)
      stop()
    } else if (edit && ready && (edit.over !== front || edit.seen !== project)) {
      setEdit({ ...edit, over: front, seen: project })
    }
  }, [moved, edit, ready, front, project]) // eslint-disable-line react-hooks/exhaustive-deps
  const corners = tool === 'rectangle' && vertices.length === 2
    ? rectangle(vertices[0], vertices[1]) : vertices
  const closed = !tool && vertices.length > 2
  const busy = tool !== null || vertices.length > 0 || parts.length > 0

  useEffect(() => {
    if (!showing || !busy) return
    const cancel = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && !document.querySelector('dialog[open]')) stop()
    }
    window.addEventListener('keydown', cancel)
    return () => window.removeEventListener('keydown', cancel)
  }, [showing, busy])

  /** The cell types to split. While adjusting a gate, the one it was drawn in. */
  const drawingOnly = tool === 'spots' || tool === 'outlines' || redrawing !== null
  const parents = editing ? (editing.length > 1 ? [editing.slice(0, -1)] : [])
    : types.map((t) => available.gates.find((g) => key(g) === t)!)
  const gate = {
    x: columnOf(edit?.x ?? names.x), y: columnOf(edit?.y ?? names.y), log: [axisSettings[0].log, axisSettings[1].log] as [boolean, boolean],
    vertices, data, parents, region: data === 'cells' ? null : region,
  }
  // Count again after anything that changes which cells the gate would hold.
  const question = closed && !redrawing ? JSON.stringify([gate, ids, project.revision]) : ''
  const inside = question && count?.question === question ? count.answer : null
  useEffect(() => {
    if (!question) return
    let current = true
    const timer = setTimeout(() => {
      Promise.all(samples.map((s) => previewGate(s.id, { ...gate, revision: project.revision }))).then((found) => current && setCount({
        question,
        answer: { inside: found.reduce((n, r) => n + r.inside, 0), total: found.reduce((n, r) => n + r.total, 0) },
      }), async (reason) => {
        if (current && !await caughtUp(reason)) setCount({ question, answer: describeError(reason) })
      })
    }, 100)
    return () => { current = false; clearTimeout(timer) }
  }, [question]) // eslint-disable-line react-hooks/exhaustive-deps

  const what = data === 'cells' ? 'cells' : 'neighbourhoods'
  // Gates include cells that a slice, a region or a hidden series keeps out of sight, so say how many.
  const ignored = [
    ...(slider && loaded?.filterBy ? [`The slice is ignored, so this includes ${what} at every value of ${titleOf(loaded.filterBy, available)}.`] : []),
    ...(data === 'cells' && region ? ['The choice of regions is ignored.'] : []),
    ...(front.some((l) => styles[l.id]?.hidden) ? ['Hidden series are included.'] : []),
  ]
  const partial = ignored.length > 0 || Boolean(editing && types.length)
  const unshown = useMemo(() => {
    if (!partial || !inside || typeof inside === 'string' || !ready) return ''
    const outline = show(vertices) as Point[]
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
    return inside.inside > seen ? `Includes ${(inside.inside - seen).toLocaleString()} ${what} that are not shown` : ''
  }, [inside, partial, ready, series]) // eslint-disable-line react-hooks/exhaustive-deps

  const click = ([px, py]: Point) => {
    if (!ready) return
    const point: Point = [fromPlot(scales[0], px), fromPlot(scales[1], py)]
    if (tool === 'rectangle' && vertices.length === 1) {
      setVertices(rectangle(vertices[0], point))
      setTool(null)
    } else setVertices((all) => [...all, point])
  }

  /** Make a change to what was on screen, as in `seen`. `what` would not be done otherwise. If something has changed since, without this page having
   * heard, the server refuses. Then show the change, which keeps an outline over the same cells or stops it. */
  const upToDate = async (
    seen: Project, what: string, action: (revision: number) => Promise<Project>, care?: Care,
  ): Promise<Project | null> => {
    try {
      return await submit(seen, action, care)
    } catch (reason) {
      if (!(reason instanceof Outdated)) throw reason
      onProject(reason.project)
      // The dialog for typing spots stays open, and shows this itself.
      if (spots) throw reason
      setSaving(false)
      onError(`${what}. ${reason.message}`)
      return null
    }
  }

  const tryTo = (what: string, action: (revision: number) => Promise<Project>, about?: Care['about']) => {
    onError(null)
    upToDate(project, what, action, { about }).then((next) => next && onProject(next), (reason) => onError(describeError(reason)))
  }

  const editShape = (chosen: Gate) => {
    const drawn = (g?: Gate) => JSON.stringify(g && [g.axes, g.points, g.log])
    const others = samples.filter((s) => drawn(s.gates.find((g) => key(g.path) === key(chosen.path))) !== drawn(chosen))
    const same = samples.filter((s) => !others.includes(s))
    const name = chosen.path.at(-1)
    if (others.length && !window.confirm(
      `${name} has a different shape in ${others.map((s) => s.name).join(', ')}. `
      + `Adjust it only in ${same.map((s) => s.name).join(', ')}?`,
    )) return
    stop()
    set({
      samples: same.map((s) => s.id), data: 'cells', x: `channel:${chosen.axes![0]}`, y: `channel:${chosen.axes![1]}`,
      in3d: false, types: chosen.path.length > 1 ? [key(chosen.path.slice(0, -1))] : [], regions: [], filterBy: '',
    })
    setDraw('points')
    setAxisSettings((all) => all.map((a, i) => (i < 2 ? { ...a, low: null, high: null, log: chosen.log[i] } : a)))
    setVertices(chosen.points as Point[])
    setEditing(chosen.path)
    bind(`adjusting ${name}`, [`channel:${chosen.axes![0]}`, `channel:${chosen.axes![1]}`], {
      samples: same.map((s) => s.id).toSorted((a, b) => a - b), data: 'cells', saved: savedGate(same, chosen.path),
    })
  }

  const editDrawing = (name: string) => {
    const drawing = project.drawings[name]!
    stop()
    if (drawing.kind === 'spots') onSpots(() => spotsDraft(project, name, drawing.parts.flat()))
    else {
      drawOnTissue()
      bind(`adjusting ${name}`, [X, Y], { saved: savedDrawing(project, name) })
      const [first, ...rest] = drawing.parts.map((part) => part.map(([x, y]): Point => [x, y]))
      setVertices(first)
      setParts(rest)
      setRedrawing(name)
    }
  }

  const keepDrawing = async (name: string, kind: 'spots' | 'outlines', drawn: number[][][], known: string | null) => {
    if (project.drawings[name] && name !== known && !window.confirm(`Replace ${name}?`)) return false
    const colour = project.drawings[known ?? name]?.colour ?? ''
    const next = await upToDate(edit?.seen ?? project, `${name} was not saved`, (revision) => saveDrawing(name, { kind, parts: drawn, colour, revision }), {
      about: { samples: edit ? ids : [], drawings: [name] }, after: edit ? 'untouched' : 'edits',
    })
    if (!next) return false
    stop()
    onProject(next)
    setDrawings((all) => [...new Set([...all, name])])
    return true
  }

  /** Answers whether it was changed. */
  const changeSurface = async (name: string, look: { colour?: string; opacity?: number }) => {
    onError(null)
    try {
      for (const sample of samples) {
        const own = sample.surfaces.find((x) => x.name === name)
        if (!own) continue
        const next = await upToDate(project, `${name} was not changed`, (revision) =>
          editSurface(sample.id, name, { colour: own.colour, opacity: own.opacity, ...look, revision }))
        if (!next) return false
        onProject(next)
      }
      return true
    } catch (reason) {
      onError(describeError(reason))
      return false
    }
  }

  const limits = colourRange.map((v) => String(Number(v.toPrecision(3))))
  const colourTitle = loaded?.titles[colourAt] ?? ''
  const visible = ordered.filter((l) => !styles[l.id]?.hidden)
  const listed = visible.filter((l) => !colourBy || styles[l.id]?.plain)
  const legend = colourBy || visible.length > 1 ? listed.map((l) => ({ name: l.name, colour: colourOf(l) })) : []
  const save = (kind: PictureKind) => {
    const colours = axisSettings[3].reverse ? COLOUR_MAPS[map].toReversed() : COLOUR_MAPS[map]
    const legendKey: Key = {
      ...(colourBy && !colourModel && { bar: { title: colourTitle, low: limits[0], high: limits[1], colours } }),
      items: [
        ...(colourModel ? [...colourModel.names.map((name, i) => ({ name, colour: colourModel.colours[i] })), { name: 'None', colour: noRegion }] : []),
        ...legend,
        ...samples.flatMap((s) => s.always).flatMap((text) => text.match(/.{1,60}(\s|$)/g) ?? []).map((name) => ({ name, colour: '' })),
      ],
    }
    savePicture('CytoMAP plot', kind, sharedDeck.current, axes.current, dark, legendKey)
      .catch((reason) => onError(describeError(reason)))
  }

  const status = () => {
    if (failed) return 'Not updated'
    if (loaded && !ready) return 'Updating…'
    if (typeof inside === 'string') return inside
    if (inside) return `${inside.inside.toLocaleString()} of ${inside.total.toLocaleString()} ${what} (${((100 * inside.inside) / (inside.total || 1)).toFixed(1)}%)`
    if (!loaded) return ''
    const all = samples.reduce((n, s) => n + (data === 'cells' ? s.n_cells : s[data]!.count), 0)
    return [
      `${shownCount.toLocaleString()}${narrowed ? ` of ${all.toLocaleString()}` : ''} ${what}`,
      ...(unseen ? [`${unseen.toLocaleString()} ${curves && [axisSettings[0].low, axisSettings[0].high].some((v) => v !== null)
        ? 'are outside the limits or have no value' : 'have no value to show on these axes'}`] : []),
    ].join('. ')
  }
  const pickedItem = picked && ordered.find((l) => l.id === picked.series)
  const pickedRow = picked?.at ?? 0
  const axisNames = [names.x, names.y, names.z]
  const activeAxes = settings.in3d ? [0, 1, 2] : [0, 1]
  const waiting = !ready || (missed !== '' && missed !== lost) || (imageWaiting && onTissue)
  const radii = data !== 'cells' ? [...new Set(samples.map((s) => s[data]!.radius))] : []
  // Only channels can be recorded as the sides of a cell type. Regions can use anything.
  const gateable = data !== 'cells' || [names.x, names.y].every((id) => id.startsWith('channel:'))
  const single = types.length === 1 ? types[0] : null

  /** A box whose text is not a number, so the plot does not show what was meant. */
  const unreadable = [
    ...scaled.flatMap((i) => [
      ...(Number.isNaN(axisSettings[i].low) ? [`${scaleName(i)} from`] : []), ...(Number.isNaN(axisSettings[i].high) ? [`${scaleName(i)} to`] : []),
    ]),
    ...(names.filterBy && Number.isNaN(slider?.width) ? ['Thickness of the slice'] : []),
  ]

  const drawnRows = visible.reduce((n, l) => n + (keptOf[l.id]?.length ?? l.rows.length), 0)
  /** Save what is on the plot with each cell once, or everything behind each series. */
  const exportCsv = async (which: 'plotted' | 'rows') => {
    try {
      const now = await fetchProject()
      if (now.revision !== project.revision) onProject(now)
      const used = [...loaded!.axes, loaded!.colour, loaded!.filterBy].filter((id) => id.startsWith('label:')).map((id) => id.slice(6))
      const changed = differences(project, now, { samples: ids, models: [...used, ...(region ? [region.model] : [])] })
      if (changed.length) {
        onError(`Nothing was saved, because ${changed.join(', and ')} since this was drawn. Look at the plot again, then save it.`)
        return
      }
    } catch (reason) {
      onError(describeError(reason))
      return
    }
    const once = which === 'plotted'
    const lines = ['']
    /** Each series has its own ranking, so a cell in several has no single density. */
    const ranked = loaded!.colour === DENSITY ? colourAt : -1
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
    const named = loaded!.titles.map((title, i) =>
      (blank && i === ranked ? `${title} (blank for cells in several series, which have one in each)` : title))
    lines[0] = ['Series', 'Row in sample', ...named, ...(once ? [] : ['On the plot']), ...(checks ? ['Check'] : [])].map(quote).join(',')
    saveText(once ? `CytoMAP plotted ${what}.csv` : 'CytoMAP rows of each series.csv', lines.join('\n'))
  }

  return (
    <div className="explorer">
      <section className="controls">
        {project.samples.length > 1 && (
          <details open>
            <summary>Samples</summary>
            <CheckList
              label="Samples to plot" chosen={samples.map((s) => String(s.id))}
              options={project.samples.map((s) => ({ id: String(s.id), label: s.name }))}
              onChange={(ids) => {
                if (ids.length) set({ samples: ids.map(Number) })
              }}
            />
          </details>
        )}
        <details open>
          <summary>What to plot</summary>
          {KINDS.some(({ id }) => id !== 'cells' && shared(samples, id).ready) && (
            <select aria-label="Rows to plot" value={data} onChange={(e) => set({ data: e.target.value as DataType, colour: '' })}>
              {KINDS.filter(({ id }) => shared(samples, id).ready).map((k) => <option key={k.id} value={k.id}>{k.label}</option>)}
            </select>
          )}
          {available.mixed.length > 0 && <p className="hint">{mixedNote(available.mixed)}</p>}
          {radii.length > 1 && <p className="hint">These samples have different radii: {radii.join(', ')}.</p>}
          <h3>Cell types</h3>
          <ul className="gates" aria-label="Cell types">
            {available.gates.map((path) => {
              const id = key(path)
              const own = samples.map((s) => s.gates.find((g) => key(g.path) === id)!)
              const drawn = own.find((g) => g.axes)
              const number = own.reduce((n, g) => n + g.count, 0)
              return (
                <li key={id} style={{ paddingLeft: (path.length - 1) * 12 }}>
                  <button
                    aria-pressed={types.includes(id)}
                    onClick={(e) => {
                      const others = e.shiftKey || e.metaKey || e.ctrlKey ? types.filter((t) => t !== id) : []
                      set({ types: types.includes(id) ? others : [...others, id] })
                    }}
                  >
                    <span>{path.at(-1)}</span><span>{number.toLocaleString()}</span>
                  </button>
                  <GateMenu
                    name={path.at(-1)!}
                    adjust={!drawn ? 'no' : drawn.axes!.every((a) => samples.every((s) => s.channels.includes(a))) ? 'yes' : 'missing'}
                    onEdit={() => editShape(drawn!)}
                    onRename={() => {
                      const name = window.prompt(`New name for ${path.at(-1)} in ${samples.length === 1 ? samples[0].name : `${samples.length} samples`}`, path.at(-1))
                      if (name) tryTo(`${path.at(-1)} was not renamed ${name}`, (revision) => renameGate(ids, path, name, revision), { samples: ids })
                    }}
                    onRemove={() => {
                      // Some may be in only one of the samples, and so not in the list here.
                      const inner = [...new Set(samples.flatMap((s) => s.gates.map((g) => key(g.path))).filter((g) => g.startsWith(`${id}/`)))]
                      const all = inner.slice(0, 10).map((g) => {
                        const having = samples.filter((s) => s.gates.some((o) => key(o.path) === g))
                        return `${g.slice(id.length + 1)}${having.length < samples.length ? ` (only in ${having.map((s) => s.name).join(', ')})` : ''}`
                      })
                      if (inner.length > 10) all.push(`${inner.length - 10} more`)
                      const more = inner.length ? `, and everything inside it: ${all.join(', ')}` : ''
                      if (window.confirm(`Remove ${path.at(-1)} from ${samples.length === 1 ? samples[0].name : `${samples.length} samples`}${more}? The cells are kept.`))
                        tryTo(`${path.at(-1)} was not removed`, (revision) => removeGate(ids, path, revision), { samples: ids })
                    }}
                  />
                </li>
              )
            })}
          </ul>
          {!available.gates.length && <p className="hint">Draw a gate to make a cell type.</p>}
          {available.gates.length > 1 && <p className="hint">Hold Shift to choose several.</p>}
          {available.labels.length > 0 && (
            <label>
              Only regions from
              <select value={model?.name ?? ''} onChange={(e) => set({ model: e.target.value, regions: [] })}>
                <option value="">Everything</option>
                {available.labels.map((l) => (
                  <option key={l} value={l}>{l}{project.models.find((m) => m.name === l)?.outdated ? ' (out of date)' : ''}</option>
                ))}
              </select>
            </label>
          )}
          {model?.outdated && <p className="hint">{outdatedNote(model)}</p>}
          {model && (
            <CheckList
              label="Regions to plot" chosen={regions.map(String)}
              options={model.names.map((n, i) => ({ id: String(i + 1), label: n }))}
              onChange={(ids) => set({ regions: ids.map(Number), meaning: region ? settings.meaning : meaningOf(`label:${model.name}`, project.models) })}
            />
          )}
          {narrowed && <Toggle label="Show the rest in grey" checked={grey} onChange={setGrey} />}
        </details>
        <details open>
          <summary>Axes and colour</summary>
          <label>
            Draw as
            <select value={settings.in3d ? 'points' : draw} disabled={settings.in3d} onChange={(e) => setDraw(e.target.value as Draw)}>
              <option value="points">Points</option>
              <option value="histogram">Histogram</option>
              <option value="line">Smoothed line</option>
            </select>
          </label>
          {!settings.in3d && draw === 'histogram' && (
            <>
              <label>Number of bars<input type="range" min={10} max={200} step={5} value={bars} onChange={(e) => setBars(Number(e.target.value))} /></label>
              <Toggle label="Show as % of each series" checked={percent} onChange={setPercent} />
            </>
          )}
          {!settings.in3d && draw === 'line' && (
            <>
              <label>Smoothing<input type="range" min={0.005} max={0.15} step={0.005} value={smoothness} onChange={(e) => setSmoothness(Number(e.target.value))} /></label>
              <p className="hint">Averages the vertical axis at each place along the horizontal axis.</p>
            </>
          )}
          {activeAxes.filter((i) => i !== 1 || draw !== 'histogram' || settings.in3d).map((i) => (
            <label key={i}>
              {['Horizontal axis', 'Vertical axis', 'Depth axis'][i]}
              <ColumnPicker
                value={axisNames[i]} available={available} models={project.models}
                onChange={(id) => {
                  set({ [(['x', 'y', 'z'] as const)[i]]: id })
                  setAxisSettings((all) => all.map((a, j) => (j === i ? { ...a, low: null, high: null } : a)))
                }}
              />
            </label>
          ))}
          {!curves && (
            <label>
              Colour by
              <ColumnPicker
                value={names.colour} available={available} models={project.models}
                first={<><option value="">Sample and cell type</option><option value={DENSITY}>Point density</option></>}
                onChange={(colour) => {
                  set({ colour })
                  setStyles((all) => Object.fromEntries(Object.entries(all).map(([id, style]) => [id, { ...style, plain: false }])))
                  setAxisSettings((all) => all.map((a, j) => (j === 3 ? { ...a, low: null, high: null } : a)))
                }}
              />
            </label>
          )}
          {project.models.filter((m) => m.outdated && [names.x, names.y, names.colour, names.filterBy].includes(`label:${m.name}`))
            .map((m) => <p key={m.name} className="hint">{outdatedNote(m)}</p>)}
          <Toggle label="3D" checked={settings.in3d} onChange={(on) => set({ in3d: on })} />
          {settings.in3d && (
            <div className="extent">
              {['Turn', 'Tilt'].map((name, i) => (
                <label key={name}>
                  {name} (degrees)
                  <SavedInput
                    label={`${name} in degrees`} value={String(angles[i])} number
                    save={async (typed) => {
                      const v = readNumber(typed)
                      if (v === null || Number.isNaN(v)) return false
                      setAngles((all) => (i ? [all[0], Math.max(-90, Math.min(90, v))] : [v, all[1]]))
                      return true
                    }}
                  />
                </label>
              ))}
            </div>
          )}
          <label>
            Show a slice of
            <ColumnPicker
              value={names.filterBy} available={available} models={project.models} first={<option value="">Nothing</option>}
              onChange={(filterBy) => { set({ filterBy }); setSlider(null) }}
            />
          </label>
          {names.filterBy && loaded?.filterBy === names.filterBy && (
            <div className="slice">
              <input
                type="range" aria-label="Middle of the slice" min={filterRange[0]} max={filterRange[1]}
                step={(filterRange[1] - filterRange[0]) / 200}
                value={slider?.middle ?? (filterRange[0] + filterRange[1]) / 2}
                onChange={(e) => setSlider({
                  middle: Number(e.target.value), width: slider?.width ?? (filterRange[1] - filterRange[0]) / 5,
                  meaning: slider?.meaning ?? meaningOf(names.filterBy, project.models),
                })}
              />
              <label>
                Thickness
                <NumberInput
                  label="Thickness of the slice" strict drafts={drafts} value={slider?.width ?? null} placeholder="Everything"
                  onChange={(width) => setSlider(width === null ? null : {
                    middle: slider?.middle ?? (filterRange[0] + filterRange[1]) / 2, width, meaning: slider?.meaning ?? meaningOf(names.filterBy, project.models),
                  })}
                />
              </label>
            </div>
          )}
        </details>
        <details>
          <summary>Scales</summary>
          <table className="scales">
            <thead><tr><th /><th>From</th><th>To</th><th>Log</th><th>Flip</th></tr></thead>
            <tbody>
              {scaled.map((i) => {
                const change = (next: Partial<AxisSettings>) => setAxisSettings((all) => all.map((a, j) =>
                  (j === i ? { ...a, ...next, meaning: limited(a) ? a.meaning : meaningOf(scaleColumns[i], project.models) } : a)))
                const title = scaleName(i)
                return (
                  <tr key={i}>
                    <th>{title}</th>
                    <td><NumberInput label={`${title} from`} strict drafts={drafts} placeholder="Auto" value={axisSettings[i].low} onChange={(low) => change({ low })} /></td>
                    <td><NumberInput label={`${title} to`} strict drafts={drafts} placeholder="Auto" value={axisSettings[i].high} onChange={(high) => change({ high })} /></td>
                    <td><input type="checkbox" aria-label={`${title} log scale`} disabled={drawingOnly && i < 2} checked={axisSettings[i].log} onChange={(e) => change({ log: e.target.checked })} /></td>
                    <td><input type="checkbox" aria-label={`Flip ${title.toLowerCase()}`} checked={axisSettings[i].reverse} onChange={(e) => change({ reverse: e.target.checked })} /></td>
                  </tr>
                )
              })}
            </tbody>
          </table>
          {drawingOnly && <p className="hint">Distances are measured in straight lines, so these axes cannot be logarithmic while you draw.</p>}
          {axisSettings.some((a) => a.log && [a.low, a.high].some((v) => v !== null && v <= 0)) && (
            <p className="hint">A log scale cannot show zero or less, so that limit is ignored.</p>
          )}
          {[...activeAxes, ...(colourBy ? [3] : [])].some((i) => limitsConflict(axisSettings[i])) && (
            <p role="note" className="hint">
              From is more than To, so {curves && limitsConflict(axisSettings[0]) ? `no ${what} are within the limits` : 'those limits are ignored'}.
            </p>
          )}
          {!curves && (
            <Toggle
              label="Same scale on each axis" checked={squares[spaceKind(wantedAxes)]}
              onChange={(on) => setSquares((all) => ({ ...all, [spaceKind(wantedAxes)]: on }))}
            />
          )}
        </details>
        <details>
          <summary>Appearance</summary>
          <label>
            Colours
            <select value={map} onChange={(e) => setMap(e.target.value)}>
              {Object.keys(COLOUR_MAPS).map((m) => <option key={m}>{m}</option>)}
            </select>
          </label>
          <label>Point size<input type="range" min={0.5} max={10} step={0.5} value={size} onChange={(e) => setSize(Number(e.target.value))} /></label>
          <label>Opacity<input type="range" min={0.05} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(Number(e.target.value))} /></label>
          {colourModel && (
            <label className="beside">Colour outside any region<ColourInput label="Colour outside any region" value={noRegion} onChange={setNoRegion} /></label>
          )}
          <Toggle label="Dark background" checked={dark} onChange={setDark} />
          {ordered.length > 0 && <h3>Series, from back to front</h3>}
          {ordered.map((item, i) => {
            const style = styles[item.id] ?? {}
            const change = (next: Style) => setStyles((all) => ({ ...all, [item.id]: { ...style, ...next } }))
            const move = (by: number) => {
              const ids = ordered.map((l) => l.id)
              ;[ids[i], ids[i + by]] = [ids[i + by], ids[i]]
              setOrder(ids)
            }
            return (
              <div key={item.id} className="look">
                <div className="series">
                  <input type="checkbox" aria-label={`Show ${item.name}`} checked={!style.hidden} onChange={(e) => change({ hidden: !e.target.checked })} />
                  <input
                    type="color" aria-label={`Colour of ${item.name}`} value={colourOf(item)}
                    title={colourBy ? 'Use one colour for this series' : undefined}
                    onChange={(e) => change({ colour: e.target.value, plain: Boolean(colourBy) })}
                  />
                  <span>{item.name}</span>
                  <button aria-label={`Move ${item.name} back`} disabled={i === 0} onClick={() => move(-1)}>↑</button>
                  <button aria-label={`Move ${item.name} forward`} disabled={i === ordered.length - 1} onClick={() => move(1)}>↓</button>
                </div>
                <div className="series">
                  <select aria-label={`Marker of ${item.name}`} value={style.marker ?? 'circle'} onChange={(e) => change({ marker: e.target.value as Marker })}>
                    {MARKERS.map((m) => <option key={m} value={m}>{m[0].toUpperCase() + m.slice(1)}</option>)}
                  </select>
                  <NumberInput label={`Size of ${item.name}`} placeholder="Size" value={style.size ?? null} onChange={(s) => change({ size: s && s > 0 ? s : undefined })} />
                  <NumberInput
                    label={`Opacity of ${item.name}, %`} placeholder="Opacity" value={style.opacity === undefined ? null : Math.round(100 * style.opacity)}
                    onChange={(v) => change({ opacity: v === null ? undefined : Math.min(100, Math.max(0, v)) / 100 })}
                  />
                  {(style.colour || style.plain) && (
                    <button onClick={() => change({ colour: undefined, plain: false })} aria-label={`Reset the colour of ${item.name}`}>Reset colour</button>
                  )}
                </div>
              </div>
            )
          })}
        </details>
        <details>
          <summary>Surfaces, drawings and images</summary>
          <h3>Surfaces</h3>
          <CheckList
            label="Surfaces to show" chosen={surfaces} onChange={setSurfaces}
            options={surfaceNames.map((id) => ({ id, label: id }))}
            extra={(name) => {
              const own = samples.flatMap((s) => s.surfaces).find((x) => x.name === name)
              return own && (
                <span className="tools">
                  <ColourInput label={`Colour of ${name}`} value={surfaceColour(name)} onChange={(colour) => void changeSurface(name, { colour })} />
                  <SavedInput
                    label={`Opacity of ${name}, %`} number value={String(Number((100 * own.opacity).toPrecision(6)))}
                    save={async (typed) => {
                      const v = readNumber(typed)
                      if (v !== null && v >= 0 && v <= 100) return changeSurface(name, { opacity: v / 100 })
                      onError(`The opacity of ${name} was not changed. It should be from 0 to 100`)
                      return false
                    }}
                  />
                  {own.colour && <button aria-label={`Reset the colour of ${name}`} title="Use the automatic colour" onClick={() => void changeSurface(name, { colour: '' })}>↺</button>}
                </span>
              )
            }}
          />
          {surfaces.length > 0 && <p className="hint">The number is the opacity, in %.</p>}
          {!curves && settled && wantedSurfaces.filter((s, i, all) => !placed(s.axes) && all.findIndex((o) => o.name === s.name) === i).map((s) => (
            <p key={s.name} className="hint">{s.name} needs {s.axes.join(', ')} on the axes{s.axes.length === 3 && !in3d ? ', in 3D' : ''}.</p>
          ))}
          <h3>Spots and outlines</h3>
          <CheckList
            label="Drawings to show" chosen={drawings} onChange={setDrawings}
            options={Object.keys(project.drawings).map((id) => ({ id, label: id }))}
            extra={(name) => {
              const own = project.drawings[name]
              return own && (
                <span className="tools">
                  <ColourInput
                    label={`Colour of ${name}`} value={own.colour || OUTLINE_COLOUR}
                    onChange={(colour) => tryTo(`${name} was not changed`, (revision) => saveDrawing(name, { ...own, colour, revision }), { drawings: [name] })}
                  />
                  <button aria-label={`Edit ${name}`} title="Edit" onClick={() => editDrawing(name)}>✎</button>
                  <button aria-label={`Remove ${name}`} title="Remove" onClick={() => window.confirm(`Remove ${name}?`) && tryTo(`${name} was not removed`, (revision) => removeDrawing(name, revision), { drawings: [name] })}>✕</button>
                </span>
              )
            }}
          />
          {drawings.some((d) => project.drawings[d]) && !onTissue && <p className="hint">Drawings are shown on X and Y.</p>}
          <p className="hint">Drawings are only for measuring distances. Use a gate to make a cell type.</p>
          <div className="buttons">
            <button onClick={() => begin('spots')}>Draw spots</button>
            <button onClick={() => begin('outlines')}>Draw outlines</button>
            <button onClick={() => { stop(); onSpots(() => spotsDraft(project, '', [])) }}>Type spots…</button>
          </div>
          <h3>Microscope image</h3>
          <ImagePanel onChange={setImage} onWaiting={setImageWaiting} />
        </details>
      </section>
      <div className="stage">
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
                <button onClick={() => { onSpots(() => spotsDraft(project, '', vertices)); stop() }}>Edit positions…</button>
              )}
              {tool && vertices.length > 0 && <button onClick={() => setVertices(vertices.slice(0, -1))}>Undo</button>}
              {(closed || tool === 'spots' || tool === 'outlines') && (
                <button
                  className="primary" onClick={() => setSaving(true)}
                  disabled={!ready || (question !== '' && !inside)
                    || (!closed && (tool === 'spots' ? !vertices.length : vertices.length < 3 && !(parts.length && !vertices.length)))}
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
              <select className="button" aria-label="Save picture" value="" disabled={waiting || unreadable.length > 0} onChange={(e) => save(e.target.value as PictureKind)}>
                <option value="" hidden>Save picture…</option>
                {Object.keys(PICTURES).map((kind) => <option key={kind} value={kind}>As {kind}</option>)}
              </select>
              <select
                className="button" aria-label="Save as CSV" value="" disabled={!ready || unreadable.length > 0}
                title="Once each, or every row behind each series with a note of whether it could be drawn"
                onChange={(e) => void exportCsv(e.target.value as 'plotted' | 'rows')}
              >
                <option value="" hidden>Save as CSV…</option>
                <option value="plotted">{`The ${shownCount.toLocaleString()} ${what} on the plot, once each`}</option>
                <option value="rows">{`All ${drawnRows.toLocaleString()} rows of the series, drawn or not`}</option>
              </select>
            </>
          )}
          {!busy && !gateable && <small>To draw a cell type, choose a channel for each axis.</small>}
          {!busy && unreadable.length > 0 && <small role="alert">{unreadable.join(' and ')} should be a number like 50.5.</small>}
          <p role="status">{status()}{unshown && <b> {unshown}</b>}</p>
        </div>
        {doubtful.map(({ what, column, meaning, keep, clear }) => {
          const now = meaningOf(column, project.models)
          return (
            <NumbersChanged
              key={what} about={`chose the ${what}`} before={meaning ?? now} now={now} clear={`Clear the ${what}`} onKeep={() => keep(now)} onClear={clear}
            />
          )
        })}
        {(loaded ? samples : []).flatMap((s) => ([...loaded!.axes, loaded!.colour, loaded!.filterBy].some((id) => unsureOf(s, id)) ? s.warnings : s.always))
          .map((warning) => <p key={warning} role="note" className="notes">{warning}</p>)}
        <div className="plot" ref={holder} data-ready={ready || undefined}>
          {complete && box.width > 0 && (
            <PlotCanvas
              series={curves ? NO_POINTS : series} scales={scales} labels={titles} shapes={drawnShapes}
              outlines={outlines} vertices={settled && !in3d ? show(corners) as Point[] : []} closed={closed} drawing={tool !== null && ready && !in3d} dark={dark}
              size={box} showing={showing} axes={axes} onClick={click}
              angles={angles} onAngles={setAngles}
              picture={image && onTissue && !axisSettings[0].log && !axisSettings[1].log ? {
                url: image.url, opacity: image.opacity,
                bounds: [
                  toPlot(scales[0], image.extent[0]), toPlot(scales[1], image.extent[1]),
                  toPlot(scales[0], image.extent[2]), toPlot(scales[1], image.extent[3]),
                ],
              } : null}
              onPick={(id, index) => ready && setPicked({ series: id, at: keptOf[id]?.[index] ?? index })}
              onMoveVertex={(index, [x, y]) => {
                if (!ready) return
                const moved: Point = [fromPlot(scales[0], x), fromPlot(scales[1], y)]
                setVertices((all) => all.map((v, i) => (i === index ? moved : v)))
              }}
            />
          )}
          {!complete && !failed && <p className="loading">Loading…</p>}
          {complete && !ready && !failed && <p className="stale updating" aria-hidden>Updating the plot…</p>}
          {failed && (
            <p role="alert" className="stale">
              {complete ? 'This plot has not been updated. ' : ''}{failed} <button onClick={() => setAttempt((n) => n + 1)}>Try again</button>
            </p>
          )}
          {complete && (
            <div className="legend" style={dark ? { color: '#f2f2f2', background: '#0c0c0fcc' } : undefined}>
              {colourBy && !colourModel && (
                <div className="bar">
                  <i style={{ background: gradient(map), transform: axisSettings[3].reverse ? 'scaleY(-1)' : undefined }} />
                  <span>{limits[1]}</span>
                  <span>{limits[0]}</span>
                  <b>{colourTitle}</b>
                </div>
              )}
              {colourModel && colourModel.names.slice(0, LISTED).map((n, i) => (
                <button key={n + i} title="Show only this region" onClick={() => set({ model: colourModel.name, regions: region?.model === colourModel.name && regions.length === 1 && regions[0] === i + 1 ? [] : [i + 1], meaning: meaningOf(colourBy, project.models) })}>
                  <i style={{ background: colourModel.colours[i] }} />{n}
                </button>
              ))}
              {colourModel && colourModel.names.length > LISTED && <div>and {colourModel.names.length - LISTED} more</div>}
              {colourModel && <div><i style={{ background: noRegion }} />None</div>}
              {legend.slice(0, LISTED).map(({ name, colour }) => <div key={name}><i style={{ background: colour }} />{name}</div>)}
              {legend.length > LISTED && <div>and {legend.length - LISTED} more</div>}
            </div>
          )}
          {pickedItem && (
            <div className="picked">
              <button aria-label="Close details" onClick={() => setPicked(null)}>✕</button>
              <b>{pickedItem.name}</b>
              {loaded!.titles.map((name, i) => (
                <div key={i}>{name}: {colourModel && i === colourAt
                  ? colourModel.names[pickedItem.columns[i][pickedRow] - 1] ?? 'None'
                  : Number(pickedItem.columns[i]?.[pickedRow]?.toPrecision(6))}</div>
              ))}
              {colourModel && (() => {
                const labels = pickedItem.columns[colourAt]
                const same = labels.reduce((n, l) => n + Number(l === labels[pickedRow]), 0)
                return <div>{same.toLocaleString()} {what} here ({((100 * same) / labels.length).toFixed(1)}%)</div>
              })()}
            </div>
          )}
        </div>
      </div>
      {spots && (
        <SpotsDialog
          draft={spots} saved={project.drawings[spots.editing]?.parts.flat()} project={project} onChange={(next) => onSpots(() => next)} onClose={() => onSpots(() => null)}
          onSave={async (name, typed) => {
            if (!await keepDrawing(name, 'spots', [typed], spots.editing || null)) return
            // Whatever was typed while it was being saved stays, to be saved next.
            onSpots((now) => (now === spots ? null : now && { ...now, editing: name, known: typed }))
          }}
        />
      )}
      {saving && (
        <SaveDialog
          title={drawingOnly ? 'Save drawing' : data === 'cells' ? 'Save as a cell type' : 'Save as a region'}
          initial={naming || (redrawing ?? editing?.at(-1) ?? '')}
          about={[
            drawingOnly ? 'Used for measuring distances in every sample.'
              : data === 'cells'
                ? `Made ${parents.length ? `inside ${parents.map(key).join(' and ')}` : 'from all cells'} in ${samples.length === 1 ? samples[0].name : `${samples.length} samples`}.`
                : `${parents.length ? `Made from neighbourhoods that contain ${parents.map(key).join(' or ')}. ` : ''}Can be used in any analysis of regions.`,
            ...(drawingOnly ? [] : ignored),
            ...(unshown ? [`${unshown}.`] : []),
          ].join(' ')}
          problem={!drawingOnly && typeof inside === 'string' ? `CytoMAP could not count the ${what} inside: ${inside}` : undefined}
          onClose={() => setSaving(false)}
          onSave={async (name) => {
            setNaming(name)
            if (drawingOnly) {
              const kind = tool === 'spots' ? 'spots' : 'outlines'
              const drawn = kind === 'spots' ? [vertices] : [...parts, ...(vertices.length > 2 ? [vertices] : [])]
              await keepDrawing(name, kind, drawn, redrawing)
            } else {
              const path = (parent: string[]) => key([...parent, name])
              const exists = data === 'cells'
                ? (parents.length ? parents : [[]]).some((p) => samples.some((s) => s.gates.some((g) => key(g.path) === path(p))))
                : project.models.some((m) => m.name === name)
              // Regions with the same name are one set, so making it again takes it away from every other sample.
              const others = data === 'cells' ? [] : holding(project.samples, name).filter((s) => !ids.includes(s.id))
              const also = others.length ? ` It will also be removed from ${others.map((s) => s.name).join(', ')}, which ${others.length === 1 ? 'is' : 'are'} not on this plot. `
                + 'To keep it there, cancel and choose another name.' : ''
              if (exists && name !== editing?.at(-1) && !window.confirm(`Replace ${name}?${also}`)) return
              const { samples: chosen } = edit!
              const next = await upToDate(edit!.seen, `${name} was not saved`, (revision) =>
                saveGate({ ...gate, samples: chosen, name, replace: exists, revision }), {
                about: { samples: data === 'cells' ? chosen : project.samples.map((s) => s.id), models: data === 'cells' ? [] : [name] }, after: 'untouched',
              })
              if (!next) return
              // Finish before hearing about the change, which would stop it.
              stop()
              onProject(next)
              if (data === 'cells' && !single) set({ types: (parents.length ? parents : [[]]).map(path) })
            }
          }}
        />
      )}
    </div>
  )
}

/** Whether a column came from an earlier version that did not keep undefined values. */
const unsureOf = (sample: Sample, id: string) => id.startsWith('channel:') && sample.unchecked.includes(id.slice(8))
/** How a gate is saved in each of some samples, to notice when that changes. */
const savedGate = (samples: Sample[], path: string[]) => JSON.stringify(samples.toSorted((a, b) => a.id - b.id).map((s) => {
  const gate = s.gates.find((g) => key(g.path) === key(path))
  return gate && [gate.axes, gate.points, gate.log]
}))
const savedDrawing = (project: Project, name: string) => JSON.stringify(project.drawings[name]?.parts)
/** Whether these are the same cells in the same places, whatever else is known about them. */
const samePlaces = (before: Item[], after: Item[]) =>
  before.length === after.length && before.every((item) => {
    const other = after.find((l) => l.id === item.id)
    const same = (a: Uint32Array | Float32Array, b: typeof a) => a.length === b.length && a.every((v, i) => Object.is(v, b[i]))
    return other !== undefined && same(item.rows, other.rows) && [0, 1].every((axis) => same(item.columns[axis], other.columns[axis]))
  })
const NO_POINTS: Series[] = []
const rectangle = (a: Point, b: Point): Point[] => [a, [b[0], a[1]], b, [a[0], b[1]]]
const quote = (text: string) => (/[",\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text)
