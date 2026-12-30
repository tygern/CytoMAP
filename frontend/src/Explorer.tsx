import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import {
  describeError, fetchPoints, fetchSurface, previewGate, removeGate, renameGate, saveDrawing,
  saveGate, type DataType, type Drawing, type Gate, type Point, type Project,
} from './api'
import { ImagePanel, type ImageLayer } from './ImagePanel'
import { Modal } from './Modal'
import { PlotCanvas, type Series, type Shape } from './PlotCanvas'
import {
  colourByRegion, colourByValue, COLOUR_MAPS, fromPlot, gradient, makeScales, plainAxis, range,
  rgba, SERIES, toPlot, type AxisSettings,
} from './plotMath'
import { savePicture, saveText } from './saving'
import { sharedDeck } from './SharedDrawing'
import { CheckList, chosenSamples, key, NumberInput, shared, Toggle } from './widgets'

const DENSITY = 'Point density'
const KINDS: { id: DataType; label: string }[] = [
  { id: 'cells', label: 'Cells' },
  { id: 'raster', label: 'Raster neighbourhoods' },
  { id: 'cell', label: 'Cell centred neighbourhoods' },
]
type Tool = 'polygon' | 'rectangle' | 'spots' | 'outlines'
interface Style { hidden?: boolean; colour?: string; size?: number }
interface Loaded { id: string; name: string; sample: number; columns: Float32Array[]; background?: boolean }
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
    x: 'X', y: 'Y', z: 'Z', in3d: false, colour: '', filterBy: '',
  }))
  const [loaded, setLoaded] = useState<{ axes: number; items: Loaded[] } | null>(null)
  const [axisSettings, setAxisSettings] = useState<AxisSettings[]>([plainAxis, plainAxis, plainAxis, plainAxis])
  const [square, setSquare] = useState(true)
  const [dark, setDark] = useState(false)
  const [grey, setGrey] = useState(true)
  const [map, setMap] = useState('Rainbow')
  const [size, setSize] = useState(1.5)
  const [opacity, setOpacity] = useState(0.6)
  const [styles, setStyles] = useState<Record<string, Style>>({})
  const [order, setOrder] = useState<string[]>([])
  const [slider, setSlider] = useState<{ middle: number; width: number } | null>(null)
  const [tool, setTool] = useState<Tool | null>(null)
  const [vertices, setVertices] = useState<Point[]>([])
  const [parts, setParts] = useState<Point[][]>([])
  const [editing, setEditing] = useState<string[] | null>(null)
  const [saving, setSaving] = useState(false)
  const [inside, setInside] = useState<[number, number] | null>(null)
  const [picked, setPicked] = useState<{ series: string; index: number } | null>(null)
  const [surfaces, setSurfaces] = useState<string[]>([])
  const [shapes, setShapes] = useState<Record<string, { points: number[][]; faces: number[][]; axes: string[] }>>({})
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
  const columns = [...available.channels, ...available.labels, ...typeNames]
  const pick = (name: string, other: string) => (columns.includes(name) ? name : other)
  const names = {
    x: pick(settings.x, 'X'), y: pick(settings.y, 'Y'), z: pick(settings.z, 'Z'),
    colour: settings.colour === DENSITY ? DENSITY : pick(settings.colour, ''),
    filterBy: pick(settings.filterBy, ''),
  }
  const types = settings.types.filter((t) => typeNames.includes(t))
  const model = project.models.find((m) => m.name === settings.model && available.labels.includes(m.name))
  const colourModel = project.models.find((m) => m.name === names.colour && !available.channels.includes(m.name))
  const set = (change: Partial<Settings>) => setSettings((old) => ({ ...old, ...change }))

  const wanted = useMemo(() => {
    const base = [names.x, names.y, ...(settings.in3d ? [names.z] : [])]
    const asked = [...base]
    if (names.filterBy) asked.push(names.filterBy)
    // Density describes the columns before it, so ask for it only with the axes.
    if (names.colour && names.colour !== DENSITY) asked.push(names.colour)
    const region = model && settings.regions.length ? { model: model.name, regions: settings.regions } : null
    const narrowed = types.length > 0 || region !== null
    return {
      base: base.length, asked, narrowed, density: names.colour === DENSITY,
      requests: samples.flatMap((s) => (types.length ? types : [null]).map((type) => ({
        id: `${s.name}${type ? `, ${type}` : ''}`, sample: s.id, region,
        gate: type ? available.gates.find((g) => key(g) === type)! : null,
      }))),
      version: samples.map((s) => [s.gates.map((g) => g.count), s.raster, s.cell, s.n_cells]),
    }
  }, [names.x, names.y, names.z, names.colour, names.filterBy, settings.in3d, settings.regions, model, types.join('\n'), samples, available]) // eslint-disable-line react-hooks/exhaustive-deps
  const request = JSON.stringify([wanted, data])

  useEffect(() => {
    const abort = new AbortController()
    const load = async () => {
      const background = wanted.narrowed && grey
        ? samples.map((s) => ({ id: `${s.name}, others`, sample: s.id, gate: null, region: null, background: true }))
        : []
      const found = await Promise.all([...background, ...wanted.requests].map(async (r) => {
        const body = { data, columns: wanted.asked, gate: r.gate, region: r.region }
        const list = await fetchPoints(r.sample, body, abort.signal)
        if (wanted.density && !('background' in r)) {
          const axesOnly = { ...body, columns: [...wanted.asked.slice(0, wanted.base), DENSITY] }
          list.push((await fetchPoints(r.sample, axesOnly, abort.signal))[wanted.base])
        }
        return { id: r.id, name: r.id, sample: r.sample, columns: list, background: 'background' in r }
      }))
      if (!abort.signal.aborted) {
        setLoaded({ axes: wanted.base, items: found })
        setPicked(null)
      }
    }
    load().catch((reason) => abort.signal.aborted || onError(describeError(reason)))
    return () => abort.abort()
  }, [request, grey]) // eslint-disable-line react-hooks/exhaustive-deps

  // Keep showing the old points until new ones arrive. Taking the plot away in between would make the
  // browser start its graphics again, which is slow and does not work on every computer.
  const complete = loaded?.items ?? null
  const shownAxes = loaded?.axes ?? wanted.base
  const in3d = shownAxes === 3
  const filterAt = shownAxes
  const colourAt = shownAxes + (names.filterBy ? 1 : 0)
  const filterRange = useMemo(
    () => (names.filterBy && complete ? range(complete.map((l) => l.columns[filterAt]).filter(Boolean)) : [0, 1]),
    [complete, names.filterBy, filterAt],
  )

  const scales = useMemo(() => {
    const shown = complete ?? []
    const use = in3d ? [0, 1, 2] : [0, 1]
    const shape = in3d ? [1, 1, 0.6]
      : [1, box.width > 100 ? (box.height - 56) / (box.width - 72) : 0.7]
    return makeScales(
      use.map((i) => ({ columns: shown.map((l) => l.columns[i]).filter(Boolean), settings: axisSettings[i] })),
      square, shape,
    )
  }, [complete, axisSettings, square, in3d, square ? 0 : box.width, square ? 0 : box.height]) // eslint-disable-line react-hooks/exhaustive-deps

  const colourRange = useMemo((): [number, number] => {
    if (!names.colour || !complete) return [0, 1]
    const found = range(
      complete.filter((l) => !l.background).map((l) => l.columns[colourAt]).filter(Boolean), axisSettings[3].log,
    )
    return [axisSettings[3].low ?? found[0], axisSettings[3].high ?? found[1]]
  }, [complete, names.colour, colourAt, axisSettings])

  const ordered = useMemo(() => {
    const front = (complete ?? []).filter((l) => !l.background)
    const place = (id: string) => (order.includes(id) ? order.indexOf(id) : order.length)
    return front.toSorted((a, b) => place(a.id) - place(b.id))
  }, [complete, order])

  const { series, rows } = useMemo(() => {
    const made: Series[] = []
    /** Which of the loaded rows each drawn point is. */
    const rowsOf: Record<string, Uint32Array | null> = {}
    const alpha = Math.round(255 * opacity)
    const across = scales.length
    const radius = data === 'raster' && names.x === 'X' && names.y === 'Y' && !scales[0].settings.log && !scales[1].settings.log
      ? (chosenSamples(project, [ordered[0]?.sample])[0]?.raster?.radius ?? 0) : 0
    for (const item of [...(complete ?? []).filter((l) => l.background), ...ordered]) {
      const style = styles[item.id] ?? {}
      const found = item.columns
      if (style.hidden || found.length < across) continue
      let kept: Uint32Array | null = null
      if (slider && names.filterBy && found[filterAt]) {
        const [low, high] = [slider.middle - slider.width / 2, slider.middle + slider.width / 2]
        kept = Uint32Array.from(found[filterAt].keys()).filter((i) => found[filterAt][i] >= low && found[filterAt][i] <= high)
      }
      const length = kept?.length ?? found[0].length
      const positions = new Float32Array(length * across)
      scales.forEach((scale, axis) => {
        for (let i = 0; i < length; i++) positions[across * i + axis] = toPlot(scale, found[axis][kept ? kept[i] : i])
      })
      const index = ordered.indexOf(item)
      const values = !item.background && names.colour ? found[colourAt] : undefined
      let colours: Series['colours'] = item.background
        ? [150, 150, 150, 50] : rgba(style.colour ?? SERIES[index % SERIES.length], alpha)
      if (values && !style.colour) {
        const own = kept ? kept.reduce((all, row, i) => { all[i] = values[row]; return all }, new Float32Array(length)) : values
        colours = colourModel
          ? colourByRegion(own, colourModel, alpha)
          : colourByValue(own, map, colourRange, axisSettings[3].log, axisSettings[3].reverse, alpha)
      }
      rowsOf[item.id] = kept
      made.push(radius && !style.size
        ? { id: item.id, positions, colours, size: (0.28 * radius * scales[0].size) / (scales[0].high - scales[0].low), scaled: true }
        : { id: item.id, positions, colours, size: style.size ?? size })
    }
    return { series: made, rows: rowsOf }
  }, [complete, ordered, scales, styles, slider, names.filterBy, names.colour, names.x, names.y, filterAt, colourAt, colourModel, map, colourRange, axisSettings, size, opacity, data, project])

  // Surfaces
  const wantedSurfaces = samples.flatMap((s) =>
    s.surfaces.filter((x) => surfaces.includes(x.name)).map((x) => ({ id: `${s.id}/${x.name}/${x.size}`, sample: s.id, name: x.name })))
  const missing = wantedSurfaces.filter((s) => !shapes[s.id])
  useEffect(() => {
    let current = true
    for (const { id, sample, name } of missing) {
      fetchSurface(sample, name).then(
        (shape) => current && setShapes((all) => ({ ...all, [id]: shape })),
        (reason) => current && onError(describeError(reason)),
      )
    }
    return () => { current = false }
  }, [missing.map((m) => m.id).join('\n')]) // eslint-disable-line react-hooks/exhaustive-deps
  const drawnShapes: Shape[] = useMemo(() => {
    const own = [names.x, names.y, ...(in3d ? [names.z] : [])]
    return wantedSurfaces.flatMap(({ id, name }, i) => {
      const shape = shapes[id]
      if (!shape || shape.axes.length > own.length || shape.axes.some((a, j) => a !== own[j])) return []
      const corners = shape.points.map((p) => p.map((v, j) => toPlot(scales[j], v)))
      if (own.length === 3) corners.forEach((c) => c.length < 3 && c.push(0))
      return [{ id: `surface-${id}`, corners, faces: shape.faces, colour: SERIES[(surfaces.indexOf(name) + 1 + i) % SERIES.length] }]
    })
  }, [wantedSurfaces.map((s) => s.id).join('\n'), shapes, scales, names.x, names.y, names.z, in3d]) // eslint-disable-line react-hooks/exhaustive-deps

  // Gates and drawings are kept in the units of the data, so that they survive a change of scale.
  const show = (points: Point[]): Point[] => points.map(([x, y]) => [toPlot(scales[0], x), toPlot(scales[1], y)])
  const outlines = [
    ...drawings.filter((d) => project.drawings[d] && names.x === 'X' && names.y === 'Y').flatMap((name) =>
      project.drawings[name]!.parts.map((part, i) => ({
        id: `drawing-${name}-${i}`, colour: '#cc3311', dots: project.drawings[name]!.kind === 'spots',
        points: show(part.map(([x, y]) => [x, y] as Point)),
      }))),
    ...parts.map((part, i) => ({ id: `part-${i}`, points: show(part), colour: '#cc3311' })),
  ]

  const stop = () => {
    setTool(null); setVertices([]); setParts([]); setEditing(null); setInside(null); setSaving(false)
  }
  const begin = (next: Tool) => { stop(); setTool(next); set({ in3d: false }) }
  const corners = tool === 'rectangle' && vertices.length === 2
    ? rectangle(vertices[0], vertices[1]) : vertices
  const closed = !tool && vertices.length > 2

  /** The cell types to split. While adjusting a gate, the one it was drawn in. */
  const parents = editing
    ? (editing.length > 1 ? [editing.slice(0, -1)] : [])
    : types.map((t) => available.gates.find((g) => key(g) === t)!)
  const count = async (points: Point[]) => {
    onError(null)
    try {
      const results = await Promise.all(samples.map((s) =>
        previewGate(s.id, {
          x: names.x, y: names.y, vertices: smooth(points), data, parents: data === 'cells' ? parents : [],
        })))
      setInside([
        results.reduce((n, r) => n + r.inside, 0),
        results.reduce((n, r) => n + r.total, 0),
      ])
    } catch (reason) { onError(describeError(reason)) }
  }
  // Edges look straight on a log scale only if they have extra corners along the way.
  const smooth = (points: Point[]): Point[] => {
    if (!axisSettings[0].log && !axisSettings[1].log) return points
    const drawn = show(points)
    return drawn.flatMap((a, i) => {
      const b = drawn[(i + 1) % drawn.length]
      return Array.from({ length: 16 }, (_, k): Point => [
        fromPlot(scales[0], a[0] + (k / 16) * (b[0] - a[0])),
        fromPlot(scales[1], a[1] + (k / 16) * (b[1] - a[1])),
      ])
    })
  }

  const click = ([px, py]: Point) => {
    const point: Point = [fromPlot(scales[0], px), fromPlot(scales[1], py)]
    if (tool === 'rectangle' && vertices.length === 1) {
      const four = rectangle(vertices[0], point)
      setVertices(four)
      setTool(null)
      void count(four)
    } else setVertices((all) => [...all, point])
  }

  const update = async (action: Promise<Project>) => {
    onError(null)
    try { onProject(await action) } catch (reason) { onError(describeError(reason)); throw reason }
  }
  const attempt = (action: Promise<Project>) => { update(action).catch(() => {}) }

  const editShape = (gate: Gate) => {
    stop()
    set({ data: 'cells', x: gate.axes![0], y: gate.axes![1], in3d: false, types: gate.path.length > 1 ? [key(gate.path.slice(0, -1))] : [] })
    setVertices(gate.points as Point[])
    setEditing(gate.path)
  }

  const total = ordered.reduce((n, l) => n + (rows[l.id]?.length ?? l.columns[0]?.length ?? 0), 0)
  const pickedItem = picked && ordered.find((l) => l.id === picked.series)
  const pickedRow = pickedItem ? (rows[pickedItem.id]?.[picked.index] ?? picked.index) : 0
  const axisNames = [names.x, names.y, names.z]
  const activeAxes = settings.in3d ? [0, 1, 2] : [0, 1]
  const what = data === 'cells' ? 'cells' : 'neighbourhoods'
  const single = types.length === 1 ? types[0] : null

  const exportCsv = () => {
    const head = ['Series', ...wanted.asked, ...(names.colour === DENSITY ? [DENSITY] : [])]
    const lines = [head.map(quote).join(',')]
    for (const item of ordered) {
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
              onChange={(ids) => ids.length && set({ samples: ids.map(Number) })}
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
              const gate = samples[0].gates.find((g) => key(g.path) === id)!
              const number = samples.reduce((n, s) => n + s.gates.find((g) => key(g.path) === id)!.count, 0)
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
                    name={path.at(-1)!} canEdit={Boolean(gate.axes)}
                    onEdit={() => editShape(gate)}
                    onRename={() => {
                      const name = window.prompt(`New name for ${path.at(-1)} in ${samples.length === 1 ? samples[0].name : `${samples.length} samples`}`, path.at(-1))
                      if (name) attempt(renameGate(samples.map((s) => s.id), path, name))
                    }}
                    onRemove={() => {
                      const inner = available.gates.filter((g) => key(g).startsWith(`${id}/`)).length
                      const more = inner ? ` and the ${inner} inside it` : ''
                      if (window.confirm(`Remove ${path.at(-1)}${more} from the chosen samples? The cells are kept.`))
                        attempt(removeGate(samples.map((s) => s.id), path))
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
          {wanted.narrowed && <Toggle label="Show the rest in grey" checked={grey} onChange={setGrey} />}
        </details>
        <details open>
          <summary>Axes and colour</summary>
          {activeAxes.map((i) => (
            <label key={i}>
              {['Horizontal axis', 'Vertical axis', 'Depth axis'][i]}
              <ColumnPicker
                value={axisNames[i]} available={available}
                onChange={(name) => {
                  stop()
                  set({ [(['x', 'y', 'z'] as const)[i]]: name })
                  setAxisSettings((all) => all.map((a, j) => (j === i ? { ...a, low: null, high: null } : a)))
                  if (!'XYZ'.includes(name)) setSquare(false)
                }}
              />
            </label>
          ))}
          <label>
            Colour by
            <ColumnPicker
              value={names.colour} available={available}
              first={<><option value="">Sample and cell type</option><option>{DENSITY}</option></>}
              onChange={(colour) => {
                set({ colour })
                setAxisSettings((all) => all.map((a, j) => (j === 3 ? { ...a, low: null, high: null } : a)))
              }}
            />
          </label>
          <Toggle label="3D" checked={settings.in3d} onChange={(in3d) => { stop(); set({ in3d }) }} />
          <label>
            Show a slice of
            <ColumnPicker
              value={names.filterBy} available={available} first={<option value="">Nothing</option>}
              onChange={(filterBy) => { set({ filterBy }); setSlider(null) }}
            />
          </label>
          {names.filterBy && (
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
              {[...activeAxes, ...(names.colour && !colourModel ? [3] : [])].map((i) => {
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
          <Toggle label="Same scale on each axis" checked={square} onChange={setSquare} />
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
              <div key={item.id} className="series">
                <input type="checkbox" aria-label={`Show ${item.name}`} checked={!style.hidden} onChange={(e) => change({ hidden: !e.target.checked })} />
                <input type="color" aria-label={`Colour of ${item.name}`} value={style.colour ?? SERIES[i % SERIES.length]} onChange={(e) => change({ colour: e.target.value })} />
                <span>{item.name}</span>
                <NumberInput label={`Size of ${item.name}`} placeholder="Size" value={style.size ?? null} onChange={(s) => change({ size: s && s > 0 ? s : undefined })} />
                <button aria-label={`Move ${item.name} back`} disabled={i === 0} onClick={() => move(-1)}>↑</button>
                <button aria-label={`Move ${item.name} forward`} disabled={i === ordered.length - 1} onClick={() => move(1)}>↓</button>
              </div>
            )
          })}
        </details>
        <details>
          <summary>Surfaces, drawings and images</summary>
          <h3>Surfaces</h3>
          <CheckList
            label="Surfaces to show" chosen={surfaces} onChange={setSurfaces}
            options={[...new Set(samples.flatMap((s) => s.surfaces.map((x) => x.name)))].map((id) => ({ id, label: id }))}
          />
          <h3>Spots and outlines</h3>
          <CheckList
            label="Drawings to show" chosen={drawings} onChange={setDrawings}
            options={Object.keys(project.drawings).map((id) => ({ id, label: id }))}
          />
          <p className="hint">Drawings are only for measuring distances. Use a gate to make a cell type.</p>
          <div className="buttons">
            <button onClick={() => { set({ x: 'X', y: 'Y' }); begin('spots') }}>Draw spots</button>
            <button onClick={() => { set({ x: 'X', y: 'Y' }); begin('outlines') }}>Draw outlines</button>
          </div>
          <h3>Microscope image</h3>
          <ImagePanel layer={image} onChange={setImage} onError={onError} />
        </details>
      </section>
      <div className="stage">
        <div className="toolbar">
          {tool || vertices.length > 0 || parts.length > 0 ? (
            <>
              <span>
                {tool === 'rectangle' ? 'Click two opposite corners.'
                  : tool === 'spots' ? 'Click to place spots.'
                    : tool ? 'Click to place at least three corners.' : 'Drag the corners to adjust.'}
              </span>
              {tool === 'polygon' && (
                <button disabled={vertices.length < 3} onClick={() => { setTool(null); void count(vertices) }}>Finish outline</button>
              )}
              {tool === 'outlines' && (
                <button disabled={vertices.length < 3} onClick={() => { setParts([...parts, vertices]); setVertices([]) }}>Add another</button>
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
              <button onClick={() => {
                savePicture('CytoMAP plot.png', sharedDeck.current, axes.current, dark)
                  .catch((reason) => onError(describeError(reason)))
              }} disabled={!complete}>Save picture</button>
              <button onClick={exportCsv} disabled={!complete}>Save as CSV</button>
            </>
          )}
          <p role="status">
            {inside
              ? `${inside[0].toLocaleString()} of ${inside[1].toLocaleString()} ${what} (${((100 * inside[0]) / (inside[1] || 1)).toFixed(1)}%)`
              : wanted.narrowed
                ? `${total.toLocaleString()} of ${samples.reduce((n, s) => n + (data === 'cells' ? s.n_cells : s[data]!.count), 0).toLocaleString()} ${what}`
                : `${total.toLocaleString()} ${what}`}
          </p>
        </div>
        <div className="plot" ref={holder} data-ready={Boolean(complete) || undefined}>
          {complete && box.width > 0 && (
            <PlotCanvas
              series={series} scales={scales} labels={axisNames.slice(0, scales.length)} shapes={drawnShapes}
              outlines={outlines} vertices={show(corners)} closed={closed} drawing={tool !== null && !in3d} dark={dark}
              size={box} showing={showing} axes={axes} onClick={click} onFailure={onError}
              picture={image && names.x === 'X' && names.y === 'Y' && !axisSettings[0].log && !axisSettings[1].log ? {
                url: image.url, opacity: image.opacity,
                bounds: [
                  toPlot(scales[0], image.extent[0]), toPlot(scales[1], image.extent[1]),
                  toPlot(scales[0], image.extent[2]), toPlot(scales[1], image.extent[3]),
                ],
              } : null}
              onPick={(id, index) => setPicked({ series: id, index })}
              onMovedVertex={() => void count(vertices)}
              onMoveVertex={(index, [x, y]) => {
                const moved: Point = [fromPlot(scales[0], x), fromPlot(scales[1], y)]
                setVertices((all) => all.map((v, i) => (i === index ? moved : v)))
                setInside(null)
              }}
            />
          )}
          {!complete && <p className="loading">Loading…</p>}
          {complete && (
            <div className="legend" style={dark ? { color: '#f2f2f2', background: '#0c0c0fcc' } : undefined}>
              {names.colour && !colourModel && (
                <div className="bar">
                  <i style={{ background: gradient(map), transform: axisSettings[3].reverse ? 'scaleY(-1)' : undefined }} />
                  <span>{Number(colourRange[1].toPrecision(3))}</span>
                  <span>{Number(colourRange[0].toPrecision(3))}</span>
                  <b>{names.colour === DENSITY ? '% of points in less crowded places' : names.colour}</b>
                </div>
              )}
              {colourModel && colourModel.names.slice(0, 30).map((n, i) => (
                <button key={n + i} title="Show only this region" onClick={() => set({ model: colourModel.name, regions: settings.regions.length === 1 && settings.regions[0] === i + 1 ? [] : [i + 1] })}>
                  <i style={{ background: colourModel.colours[i] }} />{n}
                </button>
              ))}
              {!names.colour && ordered.length > 1 && ordered.filter((l) => !styles[l.id]?.hidden).slice(0, 30).map((item) => (
                <div key={item.id}><i style={{ background: styles[item.id]?.colour ?? SERIES[ordered.indexOf(item) % SERIES.length] }} />{item.name}</div>
              ))}
            </div>
          )}
          {pickedItem && (
            <div className="picked">
              <button aria-label="Close details" onClick={() => setPicked(null)}>✕</button>
              <b>{pickedItem.name}</b>
              {[...wanted.asked, ...(names.colour === DENSITY ? [DENSITY] : [])].map((name, i) => (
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
      {saving && (
        <SaveDialog
          title={tool === 'spots' || tool === 'outlines' ? 'Save drawing' : data === 'cells' ? 'Save as a cell type' : 'Save as a region'}
          initial={editing?.at(-1) ?? ''}
          about={
            tool === 'spots' || tool === 'outlines'
              ? 'Used for measuring distances in every sample.'
              : data === 'cells'
                ? `Made ${types.length ? `inside ${types.join(' and ')}` : 'from all cells'} in ${samples.length === 1 ? samples[0].name : `${samples.length} samples`}.`
                : 'Can be used in any analysis of regions.'
          }
          onClose={() => setSaving(false)}
          onSave={async (name) => {
            if (tool === 'spots' || tool === 'outlines') {
              const drawing: Drawing = {
                kind: tool,
                parts: tool === 'spots' ? [vertices] : [...parts, ...(vertices.length > 2 ? [vertices] : [])],
              }
              if (project.drawings[name.trim()] && !window.confirm(`Replace ${name}?`)) return
              onProject(await saveDrawing(name, drawing))
              setDrawings((all) => [...new Set([...all, name.trim()])])
            } else {
              const path = (parent: string[]) => key([...parent, name.trim()])
              const exists = data === 'cells'
                ? (parents.length ? parents : [[]]).some((p) => samples.some((s) => s.gates.some((g) => key(g.path) === path(p))))
                : project.models.some((m) => m.name === name.trim())
              if (exists && !(editing && name.trim() === editing.at(-1)) && !window.confirm(`Replace ${name}?`)) return
              onProject(await saveGate({
                samples: samples.map((s) => s.id), data, x: names.x, y: names.y,
                vertices: smooth(vertices), parents: data === 'cells' ? parents : [], name, replace: exists,
              }))
              if (data === 'cells' && !single) set({ types: (parents.length ? parents : [[]]).map(path) })
            }
            stop()
          }}
        />
      )}
    </div>
  )
}

const rectangle = (a: Point, b: Point): Point[] => [a, [b[0], a[1]], b, [a[0], b[1]]]
const quote = (text: string) => (/[",\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text)

function ColumnPicker({ value, available, first, onChange }: {
  value: string
  available: ReturnType<typeof shared>
  first?: React.ReactNode
  onChange: (name: string) => void
}) {
  return (
    <select value={value} onChange={(e) => onChange(e.target.value)}>
      {first}
      <optgroup label="Channels">{available.channels.map((c) => <option key={c}>{c}</option>)}</optgroup>
      {available.labels.length > 0 && (
        <optgroup label="Regions and clusters">{available.labels.map((c) => <option key={c}>{c}</option>)}</optgroup>
      )}
      {available.gates.length > 0 && (
        <optgroup label="Cell types">{available.gates.map((g) => <option key={key(g)}>{key(g)}</option>)}</optgroup>
      )}
    </select>
  )
}

function GateMenu({ name, canEdit, onEdit, onRename, onRemove }: {
  name: string; canEdit: boolean; onEdit: () => void; onRename: () => void; onRemove: () => void
}) {
  return (
    <select
      className="more" aria-label={`Change ${name}`} value=""
      onChange={(e) => ({ edit: onEdit, rename: onRename, remove: onRemove })[e.target.value as 'edit' | 'rename' | 'remove']()}
    >
      <option value="" hidden>⋯</option>
      {canEdit && <option value="edit">Adjust the gate</option>}
      <option value="rename">Rename…</option>
      <option value="remove">Remove…</option>
    </select>
  )
}

function SaveDialog({ title, about, initial, onClose, onSave }: {
  title: string; about: string; initial: string; onClose: () => void; onSave: (name: string) => Promise<void>
}) {
  const [name, setName] = useState(initial)
  const [error, setError] = useState<string | null>(null)
  return (
    <Modal title={title} onClose={onClose}>
      <p>{about}</p>
      {error && <p role="alert">{error}</p>}
      <footer>
        <form onSubmit={(e) => {
          e.preventDefault()
          onSave(name).catch((reason) => setError(describeError(reason)))
        }}>
          <input autoFocus aria-label="Name" placeholder="Name" value={name} onChange={(e) => setName(e.target.value)} />
          <button className="primary" disabled={!name.trim()}>Save</button>
        </form>
      </footer>
    </Modal>
  )
}
