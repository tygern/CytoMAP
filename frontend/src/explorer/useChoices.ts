/** What to plot: samples, cell types, regions, axes and colour. */
import { useMemo, useState } from 'react'
import type { DataType, Project } from '../api'
import { chosenSamples, key, shared, type Meaning } from '../widgets'

export const DENSITY = 'density:'
export const [X, Y, Z] = ['channel:X', 'channel:Y', 'channel:Z']
export type Draw = 'points' | 'histogram' | 'line'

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
  draw: Draw
  colour: string
  filterBy: string
}

/** Samples, channels and cell types can disappear, so everything here except `settings` still exists. */
export function useChoices(project: Project) {
  const [settings, setSettings] = useState<Settings>(() => ({
    samples: [project.samples[0].id], data: 'cells', types: [], model: '', regions: [],
    x: X, y: Y, z: Z, in3d: false, draw: 'points', colour: '', filterBy: '',
  }))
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
  return {
    settings,
    set: (change: Partial<Settings>) => setSettings((old) => ({ ...old, ...change })),
    samples,
    /** The numbers of the samples. Their order makes no difference to what is drawn on them. */
    ids: samples.map((s) => s.id).toSorted((a, b) => a - b),
    data,
    /** What each point is. */
    what: data === 'cells' ? 'cells' : 'neighbourhoods',
    available, names, types, model, region,
    axes: settings.in3d ? [names.x, names.y, names.z] : [names.x, names.y],
    /** Whether some of the points are left out. */
    narrowed: types.length > 0 || region !== null,
  }
}
export type Choices = ReturnType<typeof useChoices>
