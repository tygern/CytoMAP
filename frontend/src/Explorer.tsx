import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import {
  describeError, editSurface, fetchPoints, fetchSurface, previewGate, removeDrawing, removeGate, renameGate, saveDrawing,
  saveGate, type Column, type DataType, type Gate, type Point, type Project,
} from './api'
import { ColumnPicker, GateMenu, SaveDialog, SpotsDialog } from './ExplorerParts'
import { ImagePanel, type ImageLayer } from './ImagePanel'
import { useLook } from './look'
import { MARKERS, PlotCanvas, type Marker, type Outline, type Series, type Shape } from './PlotCanvas'
import {
  averageAlong, colourByRegion, colourByValue, COLOUR_MAPS, countAlong, fromPlot, gradient, insideOutline,
  makeScales, plainAxis, range, rgba, seriesColour, toPlot, type AxisSettings, type Scale,
} from './plotMath'
import { PICTURES, savePicture, saveText, type Key, type PictureKind } from './saving'
import { sharedDeck } from './SharedDrawing'
import { CheckList, chosenSamples, ColourInput, columnOf, key, NumberInput, shared, titleOf, Toggle } from './widgets'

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
interface Item { id: string; name: string; sample: number; columns: Float32Array[]; background: boolean }
/** Points, and what they were loaded for. The choices may have changed since. */
interface Loaded {
  request: string
  data: DataType
  axes: string[]
  filterBy: string
  colour: string
  /** What each column is called. */
  titles: string[]
  /** How many different cells there are, when they may be in several of the chosen types. */
  distinct: number | null
  items: Item[]
}
/** Columns are written "kind:name", since different kinds can share a name. */
interface Settings {
  samples: number[]
  data: DataType
  types: string[]
  model: string
  regions: number[]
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
}

/** A plot of cells or neighbourhoods, with its own choice of samples and axes. */
export function Explorer({ project, onProject, onError, showing }: Props) {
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
  const [slider, setSlider] = useState<{ middle: number; width: number } | null>(null)
  const [tool, setTool] = useState<Tool | null>(null)
  const [vertices, setVertices] = useState<Point[]>([])
  const [parts, setParts] = useState<Point[][]>([])
  const [editing, setEditing] = useState<string[] | null>(null)
  /** The saved outlines being adjusted. */
  const [redrawing, setRedrawing] = useState<string | null>(null)
  const [spots, setSpots] = useState<{ name: string; spots: number[][] } | null>(null)
  const [saving, setSaving] = useState(false)
  const [inside, setInside] = useState<{ inside: number; total: number } | string | null>(null)
  const [picked, setPicked] = useState<{ series: string; index: number } | null>(null)
  const [surfaces, setSurfaces] = useState<string[]>([])
  const [shapes, setShapes] = useState<Record<string, SurfaceShape & { revision: number }>>({})
  const [drawings, setDrawings] = useState<string[]>([])
  const [image, setImage] = useState<ImageLayer | null>(null)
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
  const region = model && settings.regions.length ? { model: model.name, regions: settings.regions } : null
  const set = (change: Partial<Settings>) => setSettings((old) => ({ ...old, ...change }))
  const wantedAxes = settings.in3d ? [names.x, names.y, names.z] : [names.x, names.y]
  const narrowed = types.length > 0 || region !== null

  const wanted = {
    data, axes: wantedAxes, filterBy: names.filterBy, colour: names.colour, region, types,
    samples: samples.map((s) => [s.id, s.name]), grey: grey && narrowed, revision: project.revision,
  }
  const request = JSON.stringify(wanted)

  useEffect(() => {
    const abort = new AbortController()
    const load = async () => {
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
        const body = { data, gate, region: item.background ? null : region }
        const [found, density] = await Promise.all([
          fetchPoints(s.id, { ...body, columns: refs(asked) }, abort.signal),
          names.colour === DENSITY && !item.background
            ? fetchPoints(s.id, { ...body, columns: refs([...wantedAxes, DENSITY]) }, abort.signal) : [],
        ])
        return { ...item, sample: s.id, columns: [...found, ...density.slice(wantedAxes.length)] }
      })))
      // Cells can be in several types, so ask how many different ones there are.
      const counts = types.length < 2 ? null : await Promise.all(samples.map((s) => previewGate(s.id, {
        x: columnOf(names.x), y: columnOf(names.y), log: [false, false], vertices: [[0, 0], [1, 0], [0, 1]],
        data, parents: paths, region,
      })))
      if (abort.signal.aborted) return
      setLoaded({
        request, data, axes: wantedAxes, filterBy: names.filterBy, colour: names.colour,
        titles: [...asked, ...(names.colour === DENSITY ? [DENSITY] : [])].map((id) => titleOf(id, available)),
        distinct: counts && counts.reduce((n, c) => n + c.total, 0),
        items,
      })
      setFailure(null)
      setPicked(null)
    }
    load().catch((reason) => abort.signal.aborted || setFailure({ request, message: describeError(reason) }))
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
    const usable = (limit: number | null, other: number) => (limit === null || (log && limit <= 0) ? other : limit)
    return [usable(low, found[0]), usable(high, found[1])]
  }, [complete, colourBy, colourAt, axisSettings])

  const front = useMemo(() => (complete ?? []).filter((l) => !l.background), [complete])
  const ordered = useMemo(() => {
    const place = (id: string) => (order.includes(id) ? order.indexOf(id) : order.length)
    return front.toSorted((a, b) => place(a.id) - place(b.id))
  }, [front, order])
  const colourOf = (item: Item) => styles[item.id]?.colour ?? seriesColour(front.indexOf(item))

  const { series, rows, shownCount, unseen } = useMemo(() => {
    const made: Series[] = []
    /** Which of the loaded rows each drawn point is. */
    const rowsOf: Record<string, Uint32Array | null> = {}
    const across = pointScales.length
    /** Points drawn, and points with nowhere to go on these axes. */
    const counts = { shownCount: 0, unseen: 0 }
    const radius = loaded?.data === 'raster' && shownAxes[0] === X && shownAxes[1] === Y
      && !pointScales[0].settings.log && !pointScales[1].settings.log
      ? (chosenSamples(project, [front[0]?.sample])[0]?.raster?.radius ?? 0) : 0
    for (const item of [...(complete ?? []).filter((l) => l.background), ...ordered]) {
      const style = styles[item.id] ?? {}
      const found = item.columns
      if (style.hidden) continue
      let kept: Uint32Array | null = null
      if (slider && loaded?.filterBy) {
        const [low, high] = [slider.middle - slider.width / 2, slider.middle + slider.width / 2]
        kept = Uint32Array.from(found[filterAt].keys()).filter((i) => found[filterAt][i] >= low && found[filterAt][i] <= high)
      }
      const length = kept?.length ?? found[0].length
      const positions = new Float32Array(length * across)
      pointScales.forEach((scale, axis) => {
        for (let i = 0; i < length; i++) positions[across * i + axis] = toPlot(scale, found[axis][kept ? kept[i] : i])
      })
      if (!item.background) {
        let lost = 0
        for (let i = 0; i < length; i++) {
          if (!Number.isFinite(positions[across * i] + positions[across * i + 1] + positions[across * i + across - 1])) lost++
        }
        counts.shownCount += length - lost
        counts.unseen += lost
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
      rowsOf[item.id] = kept
      const scaled = radius > 0 && !style.size
      made.push({
        id: item.id, positions, colours, marker: item.background ? 'circle' : style.marker, scaled,
        size: scaled ? (0.28 * radius * pointScales[0].size) / (pointScales[0].high - pointScales[0].low) : style.size ?? size,
      })
    }
    return { series: made, rows: rowsOf, ...counts }
  }, [loaded, ordered, pointScales, styles, slider, colourBy, colourModel, map, colourRange, axisSettings, size, opacity, noRegion, project]) // eslint-disable-line react-hooks/exhaustive-deps

  // Histograms and averages, worked out from the points that would be drawn.
  const { scales, lines } = useMemo((): { scales: Scale[]; lines: Outline[] } => {
    if (!curves) return { scales: pointScales, lines: [] }
    const [along, up] = pointScales
    const made = series.filter((s) => front.some((item) => item.id === s.id)).map((s) => {
      const places = s.positions.filter((_, i) => i % 2 === 0)
      const item = front.find((l) => l.id === s.id)!
      const kept = rows[s.id]
      const values = draw === 'histogram' ? countAlong(places, along.size, bars)
        : averageAlong(places, kept ? Float32Array.from(kept, (row) => item.columns[1][row]) : item.columns[1], along.size, smoothness)
      return { id: s.id, colour: colourOf(item), values: draw === 'histogram' && percent ? values.map((v) => (100 * v) / (places.length || 1)) : values }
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
  useEffect(() => {
    if (!missing.length) return
    let current = true
    const { revision } = project
    Promise.all(missing.map(async ({ id, sample, name }) => [id, { ...await fetchSurface(sample, name), revision }] as const)).then(
      (found) => { if (current) setShapes((all) => ({ ...all, ...Object.fromEntries(found) })) },
      (reason) => { if (current) onError(describeError(reason)) },
    )
    return () => { current = false }
  }, [missing.map((m) => m.id).join('\n'), project.revision]) // eslint-disable-line react-hooks/exhaustive-deps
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
  const outlines: Outline[] = [
    ...lines,
    ...(onTissue ? drawings.filter((d) => project.drawings[d] && d !== redrawing) : []).flatMap((name) =>
      project.drawings[name]!.parts.map((part, i): Outline => ({
        id: `drawing-${name}-${i}`, colour: project.drawings[name]!.colour || OUTLINE_COLOUR,
        kind: project.drawings[name]!.kind === 'spots' ? 'dots' : undefined, points: show(part),
      }))),
    ...parts.map((part, i) => ({ id: `part-${i}`, points: show(part), colour: OUTLINE_COLOUR })),
  ]

  const stop = () => {
    setTool(null); setVertices([]); setParts([]); setEditing(null); setRedrawing(null); setSaving(false)
  }
  const begin = (next: Tool) => { stop(); setTool(next); setDraw('points'); set({ in3d: false }) }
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
  const parents = editing ? (editing.length > 1 ? [editing.slice(0, -1)] : [])
    : types.map((t) => available.gates.find((g) => key(g) === t)!)
  const gate = {
    x: columnOf(names.x), y: columnOf(names.y), log: [axisSettings[0].log, axisSettings[1].log] as [boolean, boolean],
    vertices, data, parents, region: data === 'cells' ? null : region,
  }
  // Count again after anything that changes which cells the gate would hold.
  const question = closed && !redrawing ? JSON.stringify([gate, samples.map((s) => s.id), project.revision]) : ''
  useEffect(() => {
    setInside(null)
    if (!question) return
    let current = true
    const timer = setTimeout(() => {
      Promise.all(samples.map((s) => previewGate(s.id, gate))).then((found) => current && setInside({
        inside: found.reduce((n, r) => n + r.inside, 0), total: found.reduce((n, r) => n + r.total, 0),
      }), (reason) => current && setInside(describeError(reason)))
    }, 100)
    return () => { current = false; clearTimeout(timer) }
  }, [question]) // eslint-disable-line react-hooks/exhaustive-deps

  const what = data === 'cells' ? 'cells' : 'neighbourhoods'
  // Gates include cells that a slice, a region or a hidden series keeps out of sight, so say how many.
  const partial = Boolean((slider && loaded?.filterBy) || (data === 'cells' && region)
    || front.some((l) => styles[l.id]?.hidden) || (editing && types.length))
  const overlapping = loaded?.distinct != null && front.reduce((n, l) => n + l.columns[0].length, 0) > loaded.distinct
  const unshown = useMemo(() => {
    if (!partial || !inside || typeof inside === 'string' || !settled) return ''
    if (overlapping) return `May include ${what} that are not shown`
    const outline = show(vertices) as Point[]
    let seen = 0
    for (const { id, positions } of series) {
      if (id.endsWith('//others')) continue
      for (let i = 0; i < positions.length; i += 2) if (insideOutline(positions[i], positions[i + 1], outline)) seen++
    }
    return inside.inside > seen ? `Includes ${(inside.inside - seen).toLocaleString()} ${what} that are not shown` : ''
  }, [inside, partial, settled, series, overlapping]) // eslint-disable-line react-hooks/exhaustive-deps

  const click = ([px, py]: Point) => {
    const point: Point = [fromPlot(scales[0], px), fromPlot(scales[1], py)]
    if (tool === 'rectangle' && vertices.length === 1) {
      setVertices(rectangle(vertices[0], point))
      setTool(null)
    } else setVertices((all) => [...all, point])
  }

  const tryTo = (action: Promise<Project>) => {
    onError(null)
    action.then(onProject, (reason) => onError(describeError(reason)))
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
  }

  const editDrawing = (name: string) => {
    const drawing = project.drawings[name]!
    stop()
    if (drawing.kind === 'spots') setSpots({ name, spots: drawing.parts.flat() })
    else {
      set({ x: X, y: Y, in3d: false })
      setDraw('points')
      const [first, ...rest] = drawing.parts.map((part) => part.map(([x, y]): Point => [x, y]))
      setVertices(first)
      setParts(rest)
      setRedrawing(name)
    }
  }

  const keepDrawing = async (name: string, kind: 'spots' | 'outlines', drawn: number[][][], known: string | null) => {
    if (project.drawings[name] && name !== known && !window.confirm(`Replace ${name}?`)) return false
    onProject(await saveDrawing(name, { kind, parts: drawn, colour: project.drawings[known ?? name]?.colour ?? '' }))
    setDrawings((all) => [...new Set([...all, name])])
    return true
  }

  const changeSurface = async (name: string, change: { colour?: string; opacity?: number }) => {
    onError(null)
    try {
      for (const sample of samples) {
        const own = sample.surfaces.find((x) => x.name === name)
        if (own) onProject(await editSurface(sample.id, name, { colour: own.colour, opacity: own.opacity, ...change }))
      }
    } catch (reason) { onError(describeError(reason)) }
  }

  const limits = colourRange.map((v) => String(Number(v.toPrecision(3))))
  const colourTitle = colourBy === DENSITY ? '% of points in less crowded places' : (loaded?.titles[colourAt] ?? '')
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
      ],
    }
    savePicture('CytoMAP plot', kind, sharedDeck.current, axes.current, dark, legendKey)
      .catch((reason) => onError(describeError(reason)))
  }

  const status = () => {
    if (typeof inside === 'string') return inside
    if (inside) return `${inside.inside.toLocaleString()} of ${inside.total.toLocaleString()} ${what} (${((100 * inside.inside) / (inside.total || 1)).toFixed(1)}%)`
    if (!loaded) return ''
    const sure = !overlapping || (!slider && !unseen && visible.length === ordered.length)
    const number = overlapping && sure ? loaded.distinct! : shownCount
    const all = samples.reduce((n, s) => n + (data === 'cells' ? s.n_cells : s[data]!.count), 0)
    return [
      `${number.toLocaleString()}${narrowed ? ` of ${all.toLocaleString()}` : ''} ${what}${sure ? '' : ', counting some more than once'}`,
      ...(unseen ? [`${unseen.toLocaleString()} have no value to show on these axes`] : []),
    ].join('. ')
  }
  const pickedItem = picked && ordered.find((l) => l.id === picked.series)
  const pickedRow = pickedItem ? (rows[pickedItem.id]?.[picked.index] ?? picked.index) : 0
  const axisNames = [names.x, names.y, names.z]
  const activeAxes = settings.in3d ? [0, 1, 2] : [0, 1]
  const drawingOnly = tool === 'spots' || tool === 'outlines' || redrawing !== null
  const single = types.length === 1 ? types[0] : null

  const exportCsv = () => {
    const head = ['Series', ...loaded!.titles]
    const lines = [head.map(quote).join(',')]
    for (const item of visible) {
      const kept = rows[item.id]
      const n = kept?.length ?? item.columns[0].length
      for (let i = 0; i < n; i++) {
        const row = kept ? kept[i] : i
        lines.push([quote(item.name), ...item.columns.map((c) => (Number.isFinite(c[row]) ? c[row] : ''))].join(','))
      }
    }
    saveText('CytoMAP plot.csv', lines.join('\n'))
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
                if (!ids.length) return
                // Another sample may have its own shape for this gate, so do not adjust that too.
                if (editing) stop()
                set({ samples: ids.map(Number) })
              }}
            />
          </details>
        )}
        <details open>
          <summary>What to plot</summary>
          {KINDS.some(({ id }) => id !== 'cells' && shared(samples, id).ready) && (
            <select aria-label="Rows to plot" value={data} onChange={(e) => { stop(); set({ data: e.target.value as DataType, colour: '' }) }}>
              {KINDS.filter(({ id }) => shared(samples, id).ready).map((k) => <option key={k.id} value={k.id}>{k.label}</option>)}
            </select>
          )}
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
                      if (name) tryTo(renameGate(samples.map((s) => s.id), path, name))
                    }}
                    onRemove={() => {
                      const inner = available.gates.filter((g) => key(g).startsWith(`${id}/`)).length
                      const more = inner ? ` and the ${inner} inside it` : ''
                      if (window.confirm(`Remove ${path.at(-1)}${more} from the chosen samples? The cells are kept.`))
                        tryTo(removeGate(samples.map((s) => s.id), path))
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
                {available.labels.map((l) => <option key={l}>{l}</option>)}
              </select>
            </label>
          )}
          {model && (
            <CheckList
              label="Regions to plot" chosen={settings.regions.map(String)}
              options={model.names.map((n, i) => ({ id: String(i + 1), label: n }))}
              onChange={(ids) => set({ regions: ids.map(Number) })}
            />
          )}
          {narrowed && <Toggle label="Show the rest in grey" checked={grey} onChange={setGrey} />}
        </details>
        <details open>
          <summary>Axes and colour</summary>
          <label>
            Draw as
            <select value={settings.in3d ? 'points' : draw} disabled={settings.in3d} onChange={(e) => { stop(); setDraw(e.target.value as Draw) }}>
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
                value={axisNames[i]} available={available}
                onChange={(id) => {
                  stop()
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
                value={names.colour} available={available}
                first={<><option value="">Sample and cell type</option><option value={DENSITY}>Point density</option></>}
                onChange={(colour) => {
                  set({ colour })
                  setStyles((all) => Object.fromEntries(Object.entries(all).map(([id, style]) => [id, { ...style, plain: false }])))
                  setAxisSettings((all) => all.map((a, j) => (j === 3 ? { ...a, low: null, high: null } : a)))
                }}
              />
            </label>
          )}
          <Toggle label="3D" checked={settings.in3d} onChange={(on) => { stop(); set({ in3d: on }) }} />
          {settings.in3d && (
            <div className="extent">
              {['Turn', 'Tilt'].map((name, i) => (
                <label key={name}>
                  {name} (degrees)
                  <NumberInput
                    label={`${name} in degrees`} value={angles[i]} settled
                    onChange={(v) => v !== null && setAngles((all) => (i ? [all[0], Math.max(-90, Math.min(90, v))] : [v, all[1]]))}
                  />
                </label>
              ))}
            </div>
          )}
          <label>
            Show a slice of
            <ColumnPicker
              value={names.filterBy} available={available} first={<option value="">Nothing</option>}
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
                })}
              />
              <label>
                Thickness
                <NumberInput
                  label="Thickness of the slice" value={slider?.width ?? null} placeholder="Everything"
                  onChange={(width) => setSlider(width === null ? null : { middle: slider?.middle ?? (filterRange[0] + filterRange[1]) / 2, width })}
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
              {[...activeAxes.filter((i) => i !== 1 || !curves || draw === 'line'), ...(colourBy && !colourModel ? [3] : [])].map((i) => {
                const change = (next: Partial<AxisSettings>) =>
                  setAxisSettings((all) => all.map((a, j) => (j === i ? { ...a, ...next } : a)))
                const title = i === 3 ? 'Colour' : ['Horizontal', 'Vertical', 'Depth'][i]
                return (
                  <tr key={i}>
                    <th>{title}</th>
                    <td><NumberInput label={`${title} from`} placeholder="Auto" value={axisSettings[i].low} onChange={(low) => change({ low })} /></td>
                    <td><NumberInput label={`${title} to`} placeholder="Auto" value={axisSettings[i].high} onChange={(high) => change({ high })} /></td>
                    <td><input type="checkbox" aria-label={`${title} log scale`} checked={axisSettings[i].log} onChange={(e) => change({ log: e.target.checked })} /></td>
                    <td><input type="checkbox" aria-label={`Flip ${title.toLowerCase()}`} checked={axisSettings[i].reverse} onChange={(e) => change({ reverse: e.target.checked })} /></td>
                  </tr>
                )
              })}
            </tbody>
          </table>
          {axisSettings.some((a) => a.log && [a.low, a.high].some((v) => v !== null && v <= 0)) && (
            <p className="hint">A log scale cannot show zero or less, so that limit is ignored.</p>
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
                  <NumberInput
                    label={`Opacity of ${name}, %`} settled value={Math.round(100 * own.opacity)}
                    onChange={(v) => v !== null && void changeSurface(name, { opacity: Math.min(100, Math.max(0, v)) / 100 })}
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
                    onChange={(colour) => tryTo(saveDrawing(name, { ...own, colour }))}
                  />
                  <button aria-label={`Edit ${name}`} title="Edit" onClick={() => editDrawing(name)}>✎</button>
                  <button aria-label={`Remove ${name}`} title="Remove" onClick={() => window.confirm(`Remove ${name}?`) && tryTo(removeDrawing(name))}>✕</button>
                </span>
              )
            }}
          />
          {drawings.some((d) => project.drawings[d]) && !onTissue && <p className="hint">Drawings are shown on X and Y.</p>}
          <p className="hint">Drawings are only for measuring distances. Use a gate to make a cell type.</p>
          <div className="buttons">
            <button onClick={() => { set({ x: X, y: Y }); begin('spots') }}>Draw spots</button>
            <button onClick={() => { set({ x: X, y: Y }); begin('outlines') }}>Draw outlines</button>
            <button onClick={() => { stop(); setSpots({ name: '', spots: [] }) }}>Type spots…</button>
          </div>
          <h3>Microscope image</h3>
          <ImagePanel layer={image} onChange={setImage} onError={onError} />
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
                <button onClick={() => { setSpots({ name: '', spots: vertices }); stop() }}>Edit positions…</button>
              )}
              {tool && vertices.length > 0 && <button onClick={() => setVertices(vertices.slice(0, -1))}>Undo</button>}
              {(closed || tool === 'spots' || tool === 'outlines') && (
                <button
                  className="primary" onClick={() => setSaving(true)}
                  disabled={!closed && (tool === 'spots' ? !vertices.length : vertices.length < 3 && !(parts.length && !vertices.length))}
                >
                  Save…
                </button>
              )}
              <button onClick={stop}>Cancel</button>
            </>
          ) : (
            <>
              <button onClick={() => begin('polygon')} disabled={!complete}>Draw outline</button>
              <button onClick={() => begin('rectangle')} disabled={!complete}>Draw rectangle</button>
              <select className="button" aria-label="Save picture" value="" disabled={!complete} onChange={(e) => save(e.target.value as PictureKind)}>
                <option value="" hidden>Save picture…</option>
                {Object.keys(PICTURES).map((kind) => <option key={kind} value={kind}>As {kind}</option>)}
              </select>
              <button onClick={exportCsv} disabled={!complete}>Save as CSV</button>
            </>
          )}
          <p role="status">{status()}{unshown && <b> {unshown}</b>}</p>
        </div>
        <div className="plot" ref={holder} data-ready={loaded?.request === request || undefined}>
          {complete && box.width > 0 && (
            <PlotCanvas
              series={curves ? NO_POINTS : series} scales={scales} labels={titles} shapes={drawnShapes}
              outlines={outlines} vertices={settled && !in3d ? show(corners) as Point[] : []} closed={closed} drawing={tool !== null && settled && !in3d} dark={dark}
              size={box} showing={showing} axes={axes} onClick={click}
              angles={angles} onAngles={setAngles}
              picture={image && onTissue && !axisSettings[0].log && !axisSettings[1].log ? {
                url: image.url, opacity: image.opacity,
                bounds: [
                  toPlot(scales[0], image.extent[0]), toPlot(scales[1], image.extent[1]),
                  toPlot(scales[0], image.extent[2]), toPlot(scales[1], image.extent[3]),
                ],
              } : null}
              onPick={(id, index) => setPicked({ series: id, index })}
              onMoveVertex={(index, [x, y]) => {
                const moved: Point = [fromPlot(scales[0], x), fromPlot(scales[1], y)]
                setVertices((all) => all.map((v, i) => (i === index ? moved : v)))
              }}
            />
          )}
          {!complete && !failed && <p className="loading">Loading…</p>}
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
                <button key={n + i} title="Show only this region" onClick={() => set({ model: colourModel.name, regions: settings.regions.length === 1 && settings.regions[0] === i + 1 ? [] : [i + 1] })}>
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
          {...spots} onClose={() => setSpots(null)}
          onSave={async (name, typed) => { if (await keepDrawing(name, 'spots', [typed], spots.name || null)) setSpots(null) }}
        />
      )}
      {saving && (
        <SaveDialog
          title={drawingOnly ? 'Save drawing' : data === 'cells' ? 'Save as a cell type' : 'Save as a region'}
          initial={redrawing ?? editing?.at(-1) ?? ''}
          about={[
            drawingOnly ? 'Used for measuring distances in every sample.'
              : data === 'cells'
                ? `Made ${parents.length ? `inside ${parents.map(key).join(' and ')}` : 'from all cells'} in ${samples.length === 1 ? samples[0].name : `${samples.length} samples`}.`
                : `${parents.length ? `Made from neighbourhoods that contain ${parents.map(key).join(' or ')}. ` : ''}Can be used in any analysis of regions.`,
            ...(unshown ? [`${unshown}.`] : []),
          ].join(' ')}
          onClose={() => setSaving(false)}
          onSave={async (name) => {
            if (drawingOnly) {
              const kind = tool === 'spots' ? 'spots' : 'outlines'
              const drawn = kind === 'spots' ? [vertices] : [...parts, ...(vertices.length > 2 ? [vertices] : [])]
              if (!await keepDrawing(name, kind, drawn, redrawing)) return
            } else {
              const path = (parent: string[]) => key([...parent, name])
              const exists = data === 'cells'
                ? (parents.length ? parents : [[]]).some((p) => samples.some((s) => s.gates.some((g) => key(g.path) === path(p))))
                : project.models.some((m) => m.name === name)
              if (exists && name !== editing?.at(-1) && !window.confirm(`Replace ${name}?`)) return
              onProject(await saveGate({ ...gate, samples: samples.map((s) => s.id), name, replace: exists }))
              if (data === 'cells' && !single) set({ types: (parents.length ? parents : [[]]).map(path) })
            }
            stop()
          }}
        />
      )}
    </div>
  )
}

const NO_POINTS: Series[] = []
const rectangle = (a: Point, b: Point): Point[] => [a, [b[0], a[1]], b, [a[0], b[1]]]
const quote = (text: string) => (/[",\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text)
