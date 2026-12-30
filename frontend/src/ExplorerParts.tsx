/** Menus and dialogs used by plots. */
import { useState, type ReactNode } from 'react'
import { describeError, type Model } from './api'
import { Modal } from './Modal'
import { key, titleOf, Toggle, type shared } from './widgets'

export function ColumnPicker({ value, available, models, first, onChange }: {
  value: string
  available: ReturnType<typeof shared>
  models: Model[]
  first?: ReactNode
  onChange: (id: string) => void
}) {
  const options = (kind: string, names: string[]) => names.map((name) => {
    const id = `${kind}:${name}`
    const old = kind === 'label' && models.find((m) => m.name === name)?.outdated
    return <option key={id} value={id}>{titleOf(id, available)}{old ? ' (out of date)' : ''}</option>
  })
  return (
    <select value={value} onChange={(e) => onChange(e.target.value)}>
      {first}
      <optgroup label="Channels">{options('channel', available.channels)}</optgroup>
      {available.labels.length > 0 && <optgroup label="Regions and clusters">{options('label', available.labels)}</optgroup>}
      {available.gates.length > 0 && <optgroup label="Cell types">{options('gate', available.gates.map(key))}</optgroup>}
    </select>
  )
}

export function GateMenu({ name, adjust, onEdit, onRename, onRemove }: {
  name: string
  /** Whether it was drawn, and if so whether every sample has its axes. */
  adjust: 'yes' | 'missing' | 'no'
  onEdit: () => void
  onRename: () => void
  onRemove: () => void
}) {
  return (
    <select
      className="more" aria-label={`Change ${name}`} value=""
      onChange={(e) => ({ edit: onEdit, rename: onRename, remove: onRemove })[e.target.value as 'edit' | 'rename' | 'remove']()}
    >
      <option value="" hidden>⋯</option>
      {adjust === 'yes' && <option value="edit">Adjust the gate</option>}
      {adjust === 'missing' && <option disabled>Cannot be adjusted: a sample has no such channel</option>}
      <option value="rename">Rename…</option>
      <option value="remove">Remove…</option>
    </select>
  )
}

export function SaveDialog({ title, about, initial, problem, onClose, onSave }: {
  title: string; about: string; initial: string; onClose: () => void; onSave: (name: string) => Promise<void>
  /** Something people should agree to before saving. */
  problem?: string
}) {
  const [agreed, setAgreed] = useState(false)
  const [name, setName] = useState(initial)
  const [error, setError] = useState<string | null>(null)
  return (
    <Modal title={title} onClose={onClose}>
      <p>{about}</p>
      {problem && <p role="alert">{problem}</p>}
      {problem && <Toggle label="Save it anyway" checked={agreed} onChange={setAgreed} />}
      {error && <p role="alert">{error}</p>}
      <footer>
        <form onSubmit={(e) => {
          e.preventDefault()
          onSave(name.trim()).catch((reason) => setError(describeError(reason)))
        }}>
          <input autoFocus aria-label="Name" placeholder="Name" value={name} onChange={(e) => setName(e.target.value)} />
          <button className="primary" disabled={!name.trim() || (problem !== undefined && !agreed)}>Save</button>
        </form>
      </footer>
    </Modal>
  )
}

/** Read one spot from each line, as X, Y and perhaps Z. */
export function readSpots(text: string): number[][] {
  const spots = text.split('\n').map((line) => line.trim()).filter(Boolean).map((line) => {
    const spot = line.split(/[\s,;]+/).filter(Boolean).map(Number)
    if (spot.length < 2 || spot.length > 3 || !spot.every(Number.isFinite)) {
      throw new Error(`“${line}” should be two or three numbers, such as 120.5, 80`)
    }
    return spot
  })
  if (!spots.length) throw new Error('Type at least one spot')
  if (spots.some((spot) => spot.length !== spots[0].length)) throw new Error('Give every spot a Z, or none of them')
  return spots
}

export function SpotsDialog({ name: initial, spots, saved, onClose, onSave }: {
  /** The saved spots being edited, as they are now. Somebody may have changed them since the dialog opened. */
  saved?: number[][]
  name: string; spots: number[][]; onClose: () => void; onSave: (name: string, spots: number[][]) => Promise<void>
}) {
  const [name, setName] = useState(initial)
  const written = (list: number[][]) => list.map((spot) => spot.map((v) => Number(v.toPrecision(9))).join(', ')).join('\n')
  const [text, setText] = useState(written(spots))
  const [known, setKnown] = useState<number[][] | undefined>(spots)
  const changed = initial !== '' && JSON.stringify(saved) !== JSON.stringify(known)
  const [error, setError] = useState<string | null>(null)
  const save = async () => {
    setError(null)
    try { await onSave(name.trim(), readSpots(text)) } catch (reason) { setError(describeError(reason)) }
  }
  return (
    <Modal title="Positions of spots" onClose={onClose}>
      <p>Type one spot on each line, as X, Y or X, Y, Z. You can also paste from a spreadsheet.</p>
      <textarea aria-label="Positions" rows={12} value={text} onChange={(e) => setText(e.target.value)} />
      {changed && (
        <div role="note" className="notes">
          <p>{saved ? `Somebody changed ${initial} while you were editing it. It is now:` : `Somebody removed ${initial} while you were editing it.`}</p>
          {saved && <pre>{written(saved.slice(0, 10))}{saved.length > 10 && `\nand ${saved.length - 10} more`}</pre>}
          <div className="buttons">
            {saved && <button type="button" onClick={() => { setKnown(saved); setText(written(saved)); setError(null) }}>Use these instead</button>}
            <button type="button" onClick={() => { setKnown(saved); setError(null) }}>Keep what I typed</button>
          </div>
        </div>
      )}
      {error && <p role="alert">{error}</p>}
      <footer>
        <form onSubmit={(e) => { e.preventDefault(); void save() }}>
          <input aria-label="Name" placeholder="Name" value={name} onChange={(e) => setName(e.target.value)} />
          <button className="primary" disabled={!name.trim() || changed}>Save</button>
        </form>
      </footer>
    </Modal>
  )
}
