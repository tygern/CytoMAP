import { useState, type ReactNode } from 'react'
import type { Project, Sample } from './api'

export const key = (path: string[]) => path.join('/')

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

/** A number box that people can clear or leave half typed, such as "-". */
export function NumberInput({ value, onChange, label, placeholder }: {
  value: number | null
  onChange: (value: number | null) => void
  label: string
  placeholder?: string
}) {
  const [text, setText] = useState(value === null ? '' : String(value))
  const [shown, setShown] = useState(value)
  if (value !== shown) {
    // Something else changed the value, so show it.
    setShown(value)
    setText(value === null ? '' : String(value))
  }
  return (
    <input
      type="text" inputMode="decimal" aria-label={label} placeholder={placeholder} value={text}
      onChange={(e) => {
        setText(e.target.value)
        const typed = e.target.value.trim()
        const next = typed === '' ? null : Number(typed)
        if (next !== null && !Number.isFinite(next)) return
        setShown(next)
        onChange(next)
      }}
      onBlur={() => setText(shown === null ? '' : String(shown))}
    />
  )
}

const inAll = <T,>(lists: T[][]): T[] =>
  lists.length ? lists[0].filter((item) => lists.every((list) => list.includes(item))) : []

/** What several samples have in common, for one kind of row. */
export function shared(samples: Sample[], data: string) {
  const scans = samples.map((s) => (data === 'cells' ? s : data === 'raster' ? s.raster : s.cell))
  const known = scans.every((s) => s !== null) ? scans : []
  const paths = new Map(samples[0]?.gates.map((g) => [key(g.path), g.path]))
  return {
    gates: inAll(samples.map((s) => s.gates.map((g) => key(g.path)))).map((k) => paths.get(k)!),
    channels: inAll(known.map((s) => s!.channels)),
    labels: inAll(known.map((s) => s!.labels)),
    surfaces: inAll(samples.map((s) => s.surfaces.map((x) => x.name))),
    ready: known.length > 0,
  }
}

export const chosenSamples = (project: Project, ids: number[]) =>
  project.samples.filter((s) => ids.includes(s.id))
