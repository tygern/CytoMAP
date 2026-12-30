import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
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

/** Read a number, or null from nothing. Text that is not a number gives NaN. */
export const readNumber = (typed: string) => (typed.trim() === '' ? null : Number.isFinite(Number(typed)) ? Number(typed) : Number.NaN)

/** A number box that people can clear or leave half typed, such as "-". With `strict`, anything that is not a
 * number is kept for correction and passed on as NaN, so that it cannot be mistaken for the last number. */
export function NumberInput({ value, onChange, label, placeholder, strict, drafts }: {
  value: number | null
  onChange: (value: number | null) => unknown
  label: string
  placeholder?: string
  strict?: boolean
  /** Where to keep text that is not a number, in case this box goes away and comes back. */
  drafts?: Map<string, string>
}) {
  const written = (number: number | null) =>
    (Number.isNaN(number) ? drafts?.get(label) ?? '' : number === null ? '' : String(number))
  const [text, setText] = useState(written(value))
  const [shown, setShown] = useState(value)
  if (!Object.is(value, shown)) {
    // Something else changed the value, so show it.
    setShown(value)
    setText(written(value))
  }
  const wrong = strict ? Number.isNaN(value) : !['', '-', '.', '-.'].includes(text.trim()) && Number.isNaN(readNumber(text))
  return (
    <input
      type="text" inputMode="decimal" aria-label={label} placeholder={placeholder} value={text}
      aria-invalid={wrong || undefined}
      onChange={(e) => {
        setText(e.target.value)
        const next = readNumber(e.target.value)
        if (Number.isNaN(next)) {
          if (!strict) return
          drafts?.set(label, e.target.value)
        }
        setShown(next)
        onChange(next)
      }}
      onBlur={() => { if (!Number.isNaN(shown)) setText(written(shown)) }}
    />
  )
}

/** A box that saves what is typed once people press Enter or move on. Until that is known to have worked, the text
 * stays, with what is really saved beside it. */
export function SavedInput({ value, save, label, placeholder, number, onTyped }: {
  /** What is saved now. */
  value: string
  /** Answers whether it was saved. */
  save: (typed: string) => Promise<boolean>
  label: string
  placeholder?: string
  number?: boolean
  /** Hears of text that is not saved yet, and null once there is none. */
  onTyped?: (typed: string | null) => void
}) {
  /** What people typed, or null once that is what is saved. */
  const [typed, setTyped] = useState<string | null>(null)
  /** It is not tried again until people change it or press Enter. */
  const [refused, setRefused] = useState(false)
  /** The same text, whether people have finished typing it, and what is being sent. Answers find these as they are
   * by then. */
  const now = useRef({ typed: null as string | null, finished: false, sending: null as string | null })
  const latest = useRef(save)
  useLayoutEffect(() => { latest.current = save })
  const type = (text: string | null) => {
    now.current.typed = text
    now.current.finished = false
    setTyped(text)
    setRefused(false)
    onTyped?.(text)
  }
  const matches = typed !== null && (typed === value || (number === true && [typed, value].every((text) => text.trim() !== '') && Number(typed) === Number(value)))
  useEffect(() => {
    // Somebody else saved the same.
    if (refused && matches) type(null)
  })
  const finish = async () => {
    const box = now.current
    if (box.typed === null || box.typed === box.sending) return
    if (matches && box.sending === null) {
      type(null)
      return
    }
    box.finished = true
    if (box.sending !== null) return
    // Whatever was typed while waiting for an answer is sent after it.
    while (box.finished && box.typed !== null) {
      box.finished = false
      box.sending = box.typed
      const made = await latest.current(box.sending)
      const newer = box.typed !== box.sending
      box.sending = null
      if (made && !newer) type(null)
      if (!made) {
        // Look at what is saved now before sending anything else.
        box.finished = false
        setRefused(true)
      }
    }
  }
  return (
    <span className="saved">
      <input
        type="text" inputMode={number ? 'decimal' : undefined} aria-label={label} placeholder={placeholder} value={typed ?? value}
        aria-invalid={refused || undefined}
        onChange={(e) => type(e.target.value)} onBlur={() => { if (!refused) void finish() }}
        onKeyDown={(e) => {
          if (e.key !== 'Enter') return
          e.preventDefault()
          void finish()
          e.currentTarget.blur()
        }}
      />
      {typed !== null && !matches && <small>Saved: {value || 'nothing'}</small>}
    </span>
  )
}

/** A colour that is saved once people stop changing it. */
export function ColourInput({ value, onChange, label }: {
  value: string; onChange: (colour: string) => void; label: string
}) {
  const [draft, setDraft] = useState<string | null>(null)
  // Other things may have been saved by the time that it is.
  const latest = useRef(onChange)
  useLayoutEffect(() => { latest.current = onChange })
  useEffect(() => {
    if (draft === null) return
    const timer = setTimeout(() => { setDraft(null); latest.current(draft) }, 400)
    return () => clearTimeout(timer)
  }, [draft])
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

/** What the numbers of a column stand for. If it is a set of regions, that depends on what they are called. */
export const meaningOf = (id: string, models: Model[]) =>
  [id, ...(id.startsWith('label:') ? models.find((m) => `label:${m.name}` === id)?.names ?? [] : [])].join('\n')

/** Says that numbers typed for some regions may now mean others, until people choose what to do. */
export function NumbersChanged({ about, before, now, onKeep, onClear, clear }: {
  about: string
  /** What the numbers stood for, and what they would now. See `meaningOf`. */
  before: string; now: string
  onKeep: () => void; onClear: () => void; clear: string
}) {
  const [[old, ...were], [next, ...are]] = [before, now].map((meaning) => meaning.split('\n'))
  const nameOf = (id: string) => id.slice(id.indexOf(':') + 1)
  const numbered = (names: string[]) => names.map((n, i) => `${i + 1} ${n}`).join(', ') || 'none'
  return (
    <div role="note" className="notes">
      <p>
        {old === next ? `The regions of ${nameOf(next)} have changed since you ${about}.`
          : `You ${about} for ${nameOf(old)}, which is not available now. They would be used for ${nameOf(next)} instead.`}
      </p>
      {were.length > 0 && <p>Before: {numbered(were)}</p>}
      {are.length > 0 && <p>Now: {numbered(are)}</p>}
      <div className="buttons">
        <button type="button" onClick={onClear}>{clear}</button>
        <button type="button" onClick={onKeep}>I have checked the numbers</button>
      </div>
    </div>
  )
}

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
