/** Load the chosen points. */
import { useEffect, useMemo, useState } from 'react'
import { describeError, fetchPoints, type Column, type DataType, type Sample } from '../api'
import { columnOf, key, titleOf } from '../widgets'
import { DENSITY, type Choices } from './useChoices'
import { caughtUp, type Workspace } from './workspace'

export interface Item {
  id: string
  name: string
  sample: number
  /** Which rows of the sample these are. */
  rows: Uint32Array
  columns: Float32Array[]
  background: boolean
}
/** Points, and what they were loaded for. The choices may have changed since. */
export interface Loaded {
  request: string
  data: DataType
  axes: string[]
  filterBy: string
  colour: string
  /** What each column is called. */
  titles: string[]
  items: Item[]
}

/** Whether a column came from an earlier version that did not keep undefined values. */
export const unsureOf = (sample: Sample, id: string) => id.startsWith('channel:') && sample.unchecked.includes(id.slice(8))

export function usePoints(workspace: Workspace, choices: Choices, unsure: string, showOthers: boolean) {
  const { project } = workspace
  const { samples, data, available, names, types, region } = choices
  const [loaded, setLoaded] = useState<Loaded | null>(null)
  const [failure, setFailure] = useState<{ request: string; message: string } | null>(null)
  const [attempt, setAttempt] = useState(0)
  /** The chosen point, and its place among everything that was loaded. */
  const [picked, setPicked] = useState<{ series: string; at: number } | null>(null)

  const wanted = {
    data, axes: choices.axes, filterBy: names.filterBy, colour: names.colour, region, types,
    samples: samples.map((s) => [s.id, s.name]), grey: showOthers && choices.narrowed, revision: project.revision, unsure,
  }
  const request = JSON.stringify(wanted)

  useEffect(() => {
    const abort = new AbortController()
    const load = async () => {
      if (unsure) throw new Error(unsure)
      // Density describes the columns before it, so ask for it only with the axes.
      const plain = names.colour && names.colour !== DENSITY ? [names.colour] : []
      const asked = [...wanted.axes, ...(names.filterBy ? [names.filterBy] : []), ...plain]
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
            ? fetchPoints(s.id, { ...body, columns: refs([...wanted.axes, DENSITY]) }, abort.signal) : null,
        ])
        return {
          ...item, sample: s.id, rows: found.rows,
          columns: [...found.columns, ...(density?.columns.slice(wanted.axes.length) ?? [])],
        }
      })))
      if (abort.signal.aborted) return
      // Say so wherever the title goes, such as in saved files.
      const note = (id: string) =>
        (samples.some((s) => unsureOf(s, id)) ? ' (undefined values may have been counted as 0 or 1)' : '')
      setLoaded({
        request, data, axes: wanted.axes, filterBy: names.filterBy, colour: names.colour,
        titles: [
          ...asked.map((id) => `${titleOf(id, available)}${note(id)}`),
          // Each series is ranked on its own, so the same place can have a different rank in each.
          ...(names.colour === DENSITY
            ? [`Density, as a percentile within each sample${types.length ? ' and cell type' : ''}`] : []),
        ],
        items,
      })
      setFailure(null)
      setPicked(null)
    }
    load().catch(async (reason) => {
      if (abort.signal.aborted || await caughtUp(reason, workspace)) return
      setFailure({ request, message: describeError(reason) })
    })
    return () => abort.abort()
  }, [request, attempt]) // eslint-disable-line react-hooks/exhaustive-deps

  // Neighbourhoods cannot be counted while an analysis is running, so try again when it ends.
  const retry = () => setAttempt((n) => n + 1)
  const job = project.job?.id
  useEffect(() => { if (job === undefined && failure) retry() }, [job]) // eslint-disable-line react-hooks/exhaustive-deps

  // Keep showing the old points, with their own names, until new ones arrive. Taking the plot away in
  // between would make the browser start its graphics again, which is slow and does not work everywhere.
  const items = loaded?.items ?? null
  const axes = loaded?.axes ?? wanted.axes
  return {
    loaded, items, axes, retry, picked, setPicked,
    /** The series that were asked for, without the rest in grey. */
    front: useMemo(() => (items ?? []).filter((l) => !l.background), [items]),
    failed: failure?.request === request ? failure.message : null,
    /** Whether the picture shows what the controls say. Until then nothing can be drawn, picked or saved. */
    ready: loaded?.request === request,
    /** Whether the axes on screen are the ones that were chosen. */
    settled: loaded !== null && loaded.data === data && axes.join('\n') === wanted.axes.join('\n'),
  }
}
export type Points = ReturnType<typeof usePoints>
