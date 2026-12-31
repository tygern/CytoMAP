/** Menus and dialogs used by plots. */
import { useState, type ReactNode } from 'react'
import { describeError, type Model, type Project } from './api'
import { sourceOf, workspaceName, type Source } from './edits'
import { Modal } from './Modal'
import { key, readNumber, titleOf, Toggle, type shared } from './widgets'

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
  const [busy, setBusy] = useState(false)
  return (
    <Modal title={title} onClose={onClose}>
      <p>{about}</p>
      {problem && <p role="alert">{problem}</p>}
      {problem && <Toggle label="Save it anyway" checked={agreed} onChange={setAgreed} />}
      {error && <p role="alert">{error}</p>}
      <footer>
        <form onSubmit={(e) => {
          e.preventDefault()
          setBusy(true)
          onSave(name.trim()).catch((reason) => setError(describeError(reason))).finally(() => setBusy(false))
        }}>
          <input autoFocus aria-label="Name" placeholder="Name" value={name} readOnly={busy} onChange={(e) => setName(e.target.value)} />
          <button className="primary" disabled={busy || !name.trim() || (problem !== undefined && !agreed)}>Save</button>
        </form>
      </footer>
    </Modal>
  )
}

/** Read one spot from each line, as X, Y and perhaps Z, separated by tabs, semicolons, commas or spaces. Many countries
 * write 1,5 for one and a half, so refuse any line that could be read in two ways. */
export function readSpots(text: string): number[][] {
  const spots = text.split('\n').filter((line) => line.trim()).map((line) => {
    const mark = ['\t', ';', ','].find((c) => line.includes(c))
    const parts = mark === '\t' ? line.trimEnd().split(mark) : line.trim().split(mark ?? /\s+/)
    const spot = parts.map((part) => readNumber(part) ?? Number.NaN)
    const unclear = mark === ',' && /,\S/.test(line) && /,\s/.test(line)
    if (unclear || spot.length < 2 || spot.length > 3 || spot.some(Number.isNaN))
      throw new Error(`“${line.trim().replaceAll('\t', ' | ')}” should be two or three numbers, such as 120.5, 80. Write decimals with a point, not a comma`)
    return spot
  })
  if (!spots.length) throw new Error('Type at least one spot')
  if (spots.some((spot) => spot.length !== spots[0].length)) throw new Error('Give every spot a Z, or none of them')
  return spots
}

/** Spots being typed. They are kept apart from the plot, which starts again if another workspace is opened. */
export interface SpotsDraft {
  /** The saved spots being edited, if any, and where they were when people last looked. */
  editing: string
  known?: number[][]
  name: string
  text: string
  source: Source
}
const written = (list: number[][]) => list.map((spot) => spot.map((v) => Number(v.toPrecision(9))).join(', ')).join('\n')
export const spotsDraft = (project: Project, name: string, spots: number[][]): SpotsDraft =>
  ({ editing: name, known: spots, name, text: written(spots), source: sourceOf(project) })

export function SpotsDialog({ draft, saved, project, onChange, onClose, onSave }: {
  draft: SpotsDraft
  /** The saved spots being edited, as they are now. Somebody may have changed them since the dialog opened. */
  saved?: number[][]
  project: Project
  onChange: (draft: SpotsDraft) => void
  onClose: () => void; onSave: (name: string, spots: number[][]) => Promise<void>
}) {
  const { editing, name, text } = draft
  const elsewhere = draft.source.instance !== project.instance
  const changed = !elsewhere && editing !== '' && JSON.stringify(saved) !== JSON.stringify(draft.known)
  const [error, setError] = useState<string | null>(null)
  const change = (next: Partial<SpotsDraft>) => { setError(null); onChange({ ...draft, ...next }) }
  const close = () => { if (!elsewhere || window.confirm('Discard what you typed for the earlier workspace?')) onClose() }
  const save = async () => {
    setError(null)
    try { await onSave(name.trim(), readSpots(text)) } catch (reason) { setError(describeError(reason)) }
  }
  return (
    <Modal title="Positions of spots" onClose={close}>
      <p>Type one spot on each line, as X, Y or X, Y, Z. You can also paste from a spreadsheet.</p>
      <textarea aria-label="Positions" rows={12} value={text} onChange={(e) => change({ text: e.target.value })} />
      {elsewhere && (
        <div role="note" className="notes">
          <p>You typed these for an earlier workspace, {workspaceName(draft.source)}. Copy them from here, or close this to discard them.</p>
          <button type="button" onClick={() => change({ source: sourceOf(project), editing: '' })}>Use them in this workspace</button>
        </div>
      )}
      {changed && (
        <div role="note" className="notes">
          <p>{saved ? `Somebody changed ${editing} while you were editing it. It is now:` : `Somebody removed ${editing} while you were editing it.`}</p>
          {saved && <pre>{written(saved.slice(0, 10))}{saved.length > 10 && `\nand ${saved.length - 10} more`}</pre>}
          <div className="buttons">
            {saved && <button type="button" onClick={() => change({ known: saved, text: written(saved) })}>Use these instead</button>}
            <button type="button" onClick={() => change({ known: saved })}>Keep what I typed</button>
          </div>
        </div>
      )}
      {error && <p role="alert">{error}</p>}
      <footer>
        <form onSubmit={(e) => { e.preventDefault(); void save() }}>
          <input aria-label="Name" placeholder="Name" value={name} onChange={(e) => change({ name: e.target.value })} />
          <button className="primary" disabled={!name.trim() || changed || elsewhere}>Save</button>
        </form>
      </footer>
    </Modal>
  )
}
