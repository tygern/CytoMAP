import { useEffect, useState, type ReactNode } from 'react'
import type { Column, Model, Project, Sample } from './api'

export const key = (path: string[]) => path.join('/')

/** Channels, regions and cell types can share a name, so choices are written "kind:name". */
export function columnOf(id: string): Column {
  const at = id.indexOf(':')
  const [kind, name] = [id.slice(0, at) as NonNullable<Column['kind']>, id.slice(at + 1)]
  return kind === 'gate' ? { kind, name: '', path: name.split('/') } : { kind, name, path: [] }
}

/** What to call a choice. When a cell type or region shares a channel's name, say which it is. */
export function titleOf(
  id: string, available: { channels: string[]; labels: string[]; gates: string[][]; averages: string[] },
): string {
  if (id.startsWith('density:')) return 'Point density'
  const name = id.slice(id.indexOf(':') + 1)
  const isChannel = available.channels.includes(name)
  const isLabel = available.labels.includes(name)
  if (id.startsWith('gate:')) return isChannel || isLabel ? `${name} (cell type)` : name
  if (id.startsWith('label:')) return isChannel ? `${name} (regions)` : name
  if (available.averages.includes(name)) return `${name} (average per cell)`
  return name
}

export function Toggle({ label, checked, onChange, disabled }: {
  label: ReactNode; checked: boolean; onChange: (checked: boolean) => void; disabled?: boolean
}) {
  return (
    <label className="toggle">
      <input
        type="checkbox" checked={checked} disabled={disabled}
        onChange={(e) => onChange(e.target.checked)}
      />
      <span>{label}</span>
    </label>
  )
}

/** A list of things to tick, with a way to tick them all. */
export function CheckList({ options, chosen, onChange, extra, label }: {
  options: { id: string; label: string; indent?: number }[]
  chosen: string[]
  onChange: (chosen: string[]) => void
  extra?: (id: string) => ReactNode
  label: string
}) {
  const all = options.length > 0 && options.every((o) => chosen.includes(o.id))
  return (
    <div className="checklist" role="group" aria-label={label}>
      {options.length > 1 && (
        <div className="all">
          <Toggle label="All" checked={all} onChange={(on) => onChange(on ? options.map((o) => o.id) : [])} />
        </div>
      )}
      {options.map(({ id, label: name, indent = 0 }) => (
        <div key={id} style={{ paddingLeft: indent * 12 }}>
          <Toggle
            label={name} checked={chosen.includes(id)}
            onChange={(on) => onChange(on ? [...chosen, id] : chosen.filter((c) => c !== id))}
          />
          {chosen.includes(id) && extra?.(id)}
        </div>
      ))}
      {!options.length && <p className="none">None available</p>}
    </div>
  )
}

/** A number box that people can clear or leave half typed, such as "-". With `settled`, it waits until
 * people press Enter or move on, for changes that are saved. With `strict`, anything that is not a number is
 * kept for correction and passed on as NaN, so that it cannot be mistaken for the last number. */
export function NumberInput({ value, onChange, label, placeholder, settled, strict, drafts }: {
  value: number | null
  /** With `settled`, it may answer whether the change was made. If not, the text stays to be corrected. */
  onChange: (value: number | null) => unknown
  label: string
  placeholder?: string
  settled?: boolean
  strict?: boolean
  /** Where to keep text that is not a number, in case this box goes away and comes back. */
  drafts?: Map<string, string>
}) {
  const written = (number: number | null) =>
    (Number.isNaN(number) ? drafts?.get(label) ?? '' : number === null ? '' : String(number))
  const [text, setText] = useState(written(value))
  const [shown, setShown] = useState(value)
  const [refused, setRefused] = useState(false)
  /** What was last sent to be saved. Its arrival should not disturb whatever people have typed since. */
  const [sent, setSent] = useState<number | null>()
  if (!Object.is(value, shown)) {
    // Something else changed the value, so show it.
    setShown(value)
    if (!Object.is(value, sent)) setText(written(value))
    setSent(undefined)
  }
  const read = (typed: string) => (typed.trim() === '' ? null : Number(typed))
  const wrong = refused || (strict && !settled) ? refused || Number.isNaN(value) : !['', '-', '.', '-.'].includes(text.trim()) && !Number.isFinite(read(text))
  const settle = () => {
    const next = read(text)
    const usable = next === null || Number.isFinite(next)
    if (settled && (next !== shown || refused) && (usable || strict)) {
      const answer = onChange(usable ? next : Number.NaN)
      if (answer instanceof Promise) {
        setSent(next)
        void answer.then((made) => {
          setRefused(!made)
          if (made) return
          setSent(undefined)
          setText(text)
        })
        return
      }
    }
    if (Number.isNaN(shown)) return
    // Whoever is told may refuse the change, so go back to the current value until it really changes.
    setText(written(shown))
  }
  return (
    <input
      type="text" inputMode="decimal" aria-label={label} placeholder={placeholder} value={text}
      aria-invalid={wrong || undefined}
      onChange={(e) => {
        setText(e.target.value)
        if (settled) return
        let next = read(e.target.value)
        if (next !== null && !Number.isFinite(next)) {
          if (!strict) return
          next = Number.NaN
          drafts?.set(label, e.target.value)
        }
        setShown(next)
        onChange(next)
      }}
      onBlur={settle}
      onKeyDown={(e) => { if (settled && e.key === 'Enter') { e.preventDefault(); e.currentTarget.blur() } }}
    />
  )
}

/** A colour that is saved once people stop changing it. */
export function ColourInput({ value, onChange, label }: {
  value: string; onChange: (colour: string) => void; label: string
}) {
  const [draft, setDraft] = useState<string | null>(null)
  useEffect(() => {
    if (draft === null) return
    const timer = setTimeout(() => { setDraft(null); onChange(draft) }, 400)
    return () => clearTimeout(timer)
  }, [draft]) // eslint-disable-line react-hooks/exhaustive-deps
  return <input type="color" aria-label={label} title={label} value={draft ?? value} onChange={(e) => setDraft(e.target.value)} />
}

const inAll = <T,>(lists: T[][]): T[] =>
  lists.length ? lists[0].filter((item) => lists.every((list) => list.includes(item))) : []

/** What several samples have in common, for one kind of row. */
export function shared(samples: Sample[], data: string) {
  const scans = samples.map((s) => (data === 'cells' ? s : data === 'raster' ? s.raster : s.cell))
  const known = scans.every((s) => s !== null) ? scans : []
  const everywhere = inAll(known.map((s) => s!.channels))
  const ofCells = (name: string) => samples.filter((s) => s.channels.includes(name)).length
  // A channel made for neighbourhoods is used as it is, but those of cells are averaged. The same name for one
  // of each would put different things on one axis.
  const mixed = everywhere.filter((c) => ofCells(c) > 0 && ofCells(c) < samples.length)
  const channels = everywhere.filter((c) => !mixed.includes(c))
  const paths = new Map(samples[0]?.gates.map((g) => [key(g.path), g.path]))
  return {
    gates: inAll(samples.map((s) => s.gates.map((g) => key(g.path)))).map((k) => paths.get(k)!),
    channels,
    mixed,
    /** Channels of the cells, which are averaged in each neighbourhood. Neighbourhoods also have their own. */
    averages: data === 'cells' ? []
      : channels.filter((c) => !['X', 'Y', 'Z'].includes(c) && ofCells(c) > 0),
    labels: inAll(known.map((s) => s!.labels)),
    surfaces: inAll(samples.map((s) => s.surfaces.map((x) => x.name))),
    ready: known.length > 0,
  }
}

export const mixedNote = (mixed: string[]) =>
  `${mixed.join(', ')} cannot be used for these samples together, because in some it was made for neighbourhoods and in others it is an average of the cells.`

/** Where chosen regions are now, by name, or null if the names do not say. */
export function followRegions(chosen: number[], before: string[], now: string[]): number[] | null {
  if (before.join('\n') === now.join('\n')) return chosen
  const once = (names: string[], name: string) => names.filter((n) => n === name).length === 1
  const found = chosen.map((number) => {
    const name = before[number - 1]
    return once(before, name) && once(now, name) ? now.indexOf(name) + 1 : 0
  })
  return found.includes(0) ? null : found
}

export const outdatedNote = (model: Model) =>
  `${model.name} is out of date: ${model.outdated}. Find or draw it again before relying on it.`

/** Samples that hold regions of this name, for their cells or their neighbourhoods. */
export const holding = (samples: Sample[], regions: string) =>
  samples.filter((s) => [s, s.raster, s.cell].some((table) => table?.labels.includes(regions)))

/** Put each cell type straight after the one it is inside, wherever they were first seen. */
export function asTree(paths: string[][]): string[][] {
  const known = new Set(paths.map(key))
  const children = new Map<string, string[][]>()
  for (const path of paths) {
    let above = path.slice(0, -1)
    while (above.length && !known.has(key(above))) above = above.slice(0, -1)
    children.set(key(above), [...(children.get(key(above)) ?? []), path])
  }
  const below = (id: string): string[][] => (children.get(id) ?? []).flatMap((path) => [path, ...below(key(path))])
  return below('')
}

export const chosenSamples = (project: Project, ids: number[]) =>
  project.samples.filter((s) => ids.includes(s.id))
