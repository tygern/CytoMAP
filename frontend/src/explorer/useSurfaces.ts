/** The surfaces to show, their shapes and how they look. */
import { useEffect, useMemo, useState } from 'react'
import { describeError, editSurface, fetchSurface } from '../api'
import type { Shape } from '../PlotCanvas'
import { seriesColour, toPlot } from '../plotMath'
import type { Choices } from './useChoices'
import type { Plot } from './usePlot'
import type { Points } from './usePoints'
import { caughtUp, type Workspace } from './workspace'

type SurfaceShape = Awaited<ReturnType<typeof fetchSurface>>

export function useSurfaces(workspace: Workspace, { samples }: Choices, { axes }: Points, { curves, scales, fits }: Plot) {
  const { project, onEdit, onError } = workspace
  const [chosen, setChosen] = useState<string[]>([])
  const [shapes, setShapes] = useState<Record<string, SurfaceShape & { revision: number }>>({})
  const [lost, setLost] = useState('')

  const names = [...new Set(samples.flatMap((s) => s.surfaces.map((x) => x.name)))]
  const colourOf = (name: string) =>
    samples.flatMap((s) => s.surfaces).find((x) => x.name === name)?.colour || seriesColour(names.indexOf(name) + 1)
  const wanted = samples.flatMap((s) => s.surfaces.filter((x) => chosen.includes(x.name)).map((x) => ({
    id: `${s.id}/${x.name}`, sample: s.id, name: x.name, axes: x.axes, colour: colourOf(x.name), opacity: x.opacity,
  })))
  const missing = wanted.filter((s) => shapes[s.id]?.revision !== project.revision)
  const missed = missing.length ? JSON.stringify([missing.map((m) => m.id), project.revision]) : ''
  useEffect(() => {
    if (!missing.length) return
    let current = true
    const { revision } = project
    Promise.all(missing.map(async ({ id, sample, name }) =>
      [id, { ...await fetchSurface(sample, name, revision), revision }] as const)).then(
      (found) => { if (current) setShapes((all) => ({ ...all, ...Object.fromEntries(found) })) },
      async (reason) => {
        if (!current || await caughtUp(reason, workspace)) return
        // An old shape would be worse than none.
        setShapes((all) => Object.fromEntries(Object.entries(all).filter(([id]) => !missing.some((m) => m.id === id))))
        setLost(missed)
        onError(describeError(reason))
      },
    )
    return () => { current = false }
  }, [missed]) // eslint-disable-line react-hooks/exhaustive-deps

  const drawn: Shape[] = useMemo(() => {
    if (curves) return []
    return wanted.flatMap(({ id, colour, opacity }) => {
      const shape = shapes[id]
      if (!shape || !fits(shape.axes)) return []
      const at = axes.map((a) => shape.axes.findIndex((own) => `channel:${own}` === a))
      const corners = shape.points.map((p) => at.map((from, j) => (from < 0 ? 0 : toPlot(scales[j], p[from]))))
      const faces = shape.faces.filter((face) => face.every((i) => corners[i].every(Number.isFinite)))
      return [{ id: `surface-${id}`, corners, faces, colour, opacity }]
    })
  }, [JSON.stringify(wanted), shapes, scales, axes.join('\n'), curves]) // eslint-disable-line react-hooks/exhaustive-deps

  /** Answers whether it was changed. */
  const change = async (name: string, look: { colour?: string; opacity?: number }) => {
    onError(null)
    try {
      for (const sample of samples) {
        const own = sample.surfaces.find((x) => x.name === name)
        if (own) {
          await onEdit((revision) => editSurface(
            sample.id, name, { colour: own.colour, opacity: own.opacity, ...look, revision },
          ), { harmless: true })
        }
      }
      return true
    } catch (reason) {
      onError(`${name} was not changed. ${describeError(reason)}`)
      return false
    }
  }

  return {
    names, chosen, setChosen, colourOf, drawn, change,
    waiting: missed !== '' && missed !== lost,
    /** Chosen surfaces that need other axes, each once. */
    misplaced: wanted.filter((s, i, all) => !fits(s.axes) && all.findIndex((o) => o.name === s.name) === i),
  }
}
export type Surfaces = ReturnType<typeof useSurfaces>
