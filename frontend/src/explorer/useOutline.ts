/** The gate or drawing being drawn or adjusted, from its first corner until it is saved, cancelled or stopped. */
import { useEffect, useLayoutEffect, useMemo, useState } from 'react'
import { ApiError, describeError, saveDrawing, saveGate, type DataType, type Gate, type Point, type Project } from '../api'
import { spotsDraft, type SpotsDraft } from '../ExplorerParts'
import { fromPlot } from '../plotMath'
import { columnOf, holding, key, titleOf } from '../widgets'
import { countShown, rectangle, savedDrawing, savedGate, samePlaces } from './outlines'
import { X, Y, type Choices } from './useChoices'
import { useGateCount } from './useGateCount'
import type { Plot } from './usePlot'
import type { Item, Points } from './usePoints'
import { NO_LIMITS, type Scaling } from './useScaling'
import type { Workspace } from './workspace'

export type Tool = 'polygon' | 'rectangle' | 'spots' | 'outlines'
/** What a gate or drawing in progress was started on. Its corners mean nothing anywhere else. */
interface Outlined {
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

/** `onDrawn` hears the name of each drawing that is saved. */
export function useOutline(
  workspace: Workspace, choices: Choices, scaling: Scaling, points: Points, plot: Plot, onDrawn: (name: string) => void,
) {
  const { project, onEdit, onError, showing } = workspace
  const { settings, set, samples, ids, data, what, available, names, types, region } = choices
  const { front, ready, loaded } = points
  const [tool, setTool] = useState<Tool | null>(null)
  /** The corners of the outline in hand, or the spots, in the units of the data. */
  const [vertices, setVertices] = useState<Point[]>([])
  /** The other outlines of the same drawing. */
  const [parts, setParts] = useState<Point[][]>([])
  const [edit, setEdit] = useState<Outlined | null>(null)
  /** The cell type being adjusted. */
  const [editing, setEditing] = useState<string[] | null>(null)
  /** The saved outlines being adjusted. */
  const [redrawing, setRedrawing] = useState<string | null>(null)
  /** The name last given to an outline that is not saved yet. */
  const [naming, setNaming] = useState('')
  const [saving, setSaving] = useState(false)
  const [spots, setSpots] = useState<SpotsDraft | null>(null)

  const closed = !tool && vertices.length > 2
  const busy = tool !== null || vertices.length > 0 || parts.length > 0
  const drawingOnly = tool === 'spots' || tool === 'outlines' || redrawing !== null

  // Starting and stopping

  const stop = () => {
    setTool(null); setVertices([]); setParts([]); setEdit(null); setEditing(null); setRedrawing(null); setSaving(false); setNaming('')
  }
  const bind = (what: string, [x, y] = [names.x, names.y], change: Partial<Outlined> = {}) =>
    setEdit({ samples: ids, data, x, y, seen: project, what, over: null, saved: '', ...change })
  /** Distances are measured in straight lines, so a drawing for them needs plain axes to look right. */
  const drawOnTissue = () => {
    set({ x: X, y: Y, in3d: false, draw: 'points' })
    scaling.setScales((all) => all.map((a, i) => (
      i > 1 ? a : { ...a, log: false, ...([names.x, names.y][i] !== [X, Y][i] && NO_LIMITS) })))
  }
  const begin = (next: Tool) => {
    stop()
    setTool(next)
    if (next === 'spots' || next === 'outlines') {
      drawOnTissue()
      bind('drawing', [X, Y])
    } else {
      set({ in3d: false, draw: 'points' })
      bind('drawing')
    }
  }

  const adjustGate = (chosen: Gate) => {
    const drawn = (g?: Gate) => JSON.stringify(g && [g.axes, g.points, g.log])
    const others = samples.filter((s) => drawn(s.gates.find((g) => key(g.path) === key(chosen.path))) !== drawn(chosen))
    const same = samples.filter((s) => !others.includes(s))
    const name = chosen.path.at(-1)
    if (others.length && !window.confirm(
      `${name} has a different shape in ${others.map((s) => s.name).join(', ')}. `
      + `Adjust it only in ${same.map((s) => s.name).join(', ')}?`,
    )) return
    const [x, y] = chosen.axes!.map((axis) => `channel:${axis}`)
    stop()
    set({
      samples: same.map((s) => s.id), data: 'cells', x, y, in3d: false, draw: 'points',
      types: chosen.path.length > 1 ? [key(chosen.path.slice(0, -1))] : [], regions: [], filterBy: '',
    })
    scaling.setScales((all) => all.map((a, i) => (i < 2 ? { ...a, ...NO_LIMITS, log: chosen.log[i] } : a)))
    setVertices(chosen.points as Point[])
    setEditing(chosen.path)
    bind(`adjusting ${name}`, [x, y], {
      samples: same.map((s) => s.id).toSorted((a, b) => a - b), data: 'cells', saved: savedGate(same, chosen.path),
    })
  }

  const adjustDrawing = (name: string) => {
    const drawing = project.drawings[name]!
    stop()
    if (drawing.kind === 'spots') setSpots(spotsDraft(name, drawing.parts.flat()))
    else {
      drawOnTissue()
      bind(`adjusting ${name}`, [X, Y], { saved: savedDrawing(project, name) })
      const [first, ...rest] = drawing.parts.map((part) => part.map(([x, y]): Point => [x, y]))
      setVertices(first)
      setParts(rest)
      setRedrawing(name)
    }
  }

  const moved = !edit ? null
    : edit.samples.join() !== ids.join() || edit.data !== data ? 'the samples on the plot changed'
      : edit.x !== names.x || edit.y !== names.y || settings.in3d || settings.draw !== 'points' ? 'the axes changed'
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

  useEffect(() => {
    if (!showing || !busy) return
    const cancel = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && !document.querySelector('dialog[open]')) stop()
    }
    window.addEventListener('keydown', cancel)
    return () => window.removeEventListener('keydown', cancel)
  }, [showing, busy])

  // Placing corners

  /** The place in the data of a position on the plot. */
  const inData = ([x, y]: Point): Point => [fromPlot(plot.scales[0], x), fromPlot(plot.scales[1], y)]
  const click = (at: Point) => {
    if (!ready) return
    const point = inData(at)
    if (tool === 'rectangle' && vertices.length === 1) {
      setVertices(rectangle(vertices[0], point))
      setTool(null)
    } else setVertices((all) => [...all, point])
  }
  const moveVertex = (index: number, at: Point) => {
    if (!ready) return
    const point = inData(at)
    setVertices((all) => all.map((v, i) => (i === index ? point : v)))
  }

  // Counting

  /** The cell types to split. While adjusting a gate, the one it was drawn in. */
  const parents = editing ? (editing.length > 1 ? [editing.slice(0, -1)] : [])
    : types.map((t) => available.gates.find((g) => key(g) === t)!)
  const gate = {
    x: columnOf(edit?.x ?? names.x), y: columnOf(edit?.y ?? names.y),
    log: [scaling.scales[0].log, scaling.scales[1].log] as [boolean, boolean],
    vertices, data, parents, region: data === 'cells' ? null : region,
  }
  const counting = closed && !redrawing
  const inside = useGateCount(workspace, choices, gate, counting)
  // Gates include cells that a slice, a region or a hidden series keeps out of sight, so say how many.
  const ignored = [
    ...(scaling.slider && loaded?.filterBy
      ? [`The slice is ignored, so this includes ${what} at every value of ${titleOf(loaded.filterBy, available)}.`] : []),
    ...(data === 'cells' && region ? ['The choice of regions is ignored.'] : []),
    ...(plot.visible.length < front.length ? ['Hidden series are included.'] : []),
  ]
  const partial = ignored.length > 0 || Boolean(editing && types.length)
  const unshown = useMemo(() => {
    if (!partial || !inside || typeof inside === 'string' || !ready) return ''
    const missing = inside.inside - countShown(plot.show(vertices) as Point[], plot, front)
    return missing > 0 ? `Includes ${missing.toLocaleString()} ${what} that are not shown` : ''
  }, [inside, partial, ready, plot.series]) // eslint-disable-line react-hooks/exhaustive-deps

  // Saving

  /** Save an outline or typed spots. An outline has to suit what it was last shown over. If that is refused, it goes
   * on over what is there now, unless that differs. All of this comes before hearing what is there now, which may
   * stop it and say why. */
  const keepShape = async (name: string, action: (revision: number) => Promise<Project>) => {
    const goesOn = (reason: unknown) => edit !== null && reason instanceof ApiError && reason.stale
    try {
      await onEdit(async (revision) => {
        try {
          const next = await action(revision)
          stop()
          return next
        } catch (reason) {
          if (goesOn(reason)) {
            setSaving(false)
            onError(`${name} was not saved. ${describeError(reason)}`)
          }
          throw reason
        }
      }, edit ? { seen: edit.seen } : { harmless: true })
    } catch (reason) {
      if (!goesOn(reason)) throw reason
    }
  }
  const keepDrawing = async (name: string, kind: 'spots' | 'outlines', drawn: number[][][], known: string | null) => {
    if (project.drawings[name] && name !== known && !window.confirm(`Replace ${name}?`)) return false
    const colour = project.drawings[known ?? name]?.colour ?? ''
    await keepShape(name, async (revision) => {
      const next = await saveDrawing(name, { kind, parts: drawn, colour, revision })
      onDrawn(name)
      return next
    })
    return true
  }
  const keepGate = async (name: string) => {
    const path = (parent: string[]) => key([...parent, name])
    const within = parents.length ? parents : [[]]
    const exists = data === 'cells'
      ? within.some((p) => samples.some((s) => s.gates.some((g) => key(g.path) === path(p))))
      : project.models.some((m) => m.name === name)
    // Regions with the same name are one set, so making it again takes it away from every other sample.
    const others = data === 'cells' ? [] : holding(project.samples, name).filter((s) => !ids.includes(s.id))
    const also = others.length
      ? ` It will also be removed from ${others.map((s) => s.name).join(', ')}, which ${others.length === 1 ? 'is' : 'are'}`
        + ' not on this plot. To keep it there, cancel and choose another name.' : ''
    if (exists && name !== editing?.at(-1) && !window.confirm(`Replace ${name}?${also}`)) return
    const { samples: chosen } = edit!
    await keepShape(name, async (revision) => {
      const next = await saveGate({ ...gate, samples: chosen, name, replace: exists, revision })
      if (data === 'cells' && types.length !== 1) set({ types: within.map(path) })
      return next
    })
  }
  const save = async (name: string) => {
    setNaming(name)
    if (!drawingOnly) return keepGate(name)
    const kind = tool === 'spots' ? 'spots' : 'outlines'
    await keepDrawing(name, kind, kind === 'spots' ? [vertices] : [...parts, ...(vertices.length > 2 ? [vertices] : [])], redrawing)
  }
  const saveSpots = async (name: string, typed: number[][]) => {
    if (!await keepDrawing(name, 'spots', [typed], spots!.editing || null)) return
    // Whatever was typed while it was being saved stays, to be saved next.
    setSpots((now) => (now === spots ? null : now && { ...now, editing: name }))
  }

  return {
    tool, setTool, vertices, setVertices, parts, setParts, redrawing, closed, busy,
    /** Whether this is for measuring distances, and not a gate. */
    drawingOnly,
    begin, stop, adjustGate, adjustDrawing, click, moveVertex,
    /** The corners to show. The second corner of a rectangle makes the other two. */
    corners: tool === 'rectangle' && vertices.length === 2 ? rectangle(vertices[0], vertices[1]) : vertices,
    parents, ignored, unshown,
    /** What a finished gate holds, why that is not known, or null while it is being counted. */
    inside, counting,
    saving, setSaving, save, suggested: naming || (redrawing ?? editing?.at(-1) ?? ''),
    spots, setSpots, saveSpots,
    /** Type the positions of new spots, starting with some. */
    typeSpots: (known: Point[]) => setSpots(spotsDraft('', known)),
  }
}
export type OutlineInHand = ReturnType<typeof useOutline>
