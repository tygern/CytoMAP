import { useState } from 'react'
import { describeError, importCsv, type CsvInspection, type Project } from './api'
import { Modal } from './Modal'

const AXES = ['X', 'Y', 'Z'] as const

interface Choice { original: string; name: string; include: boolean }

const choices = (names: string[]): Choice[] =>
  names.map((name) => ({ original: name, name, include: true }))
const chosen = (items: Choice[]) =>
  Object.fromEntries(items.filter((c) => c.include).map((c) => [c.original, c.name.trim()]))
const replaceAt = <T,>(items: T[], index: number, change: Partial<T>) =>
  items.map((item, i) => (i === index ? { ...item, ...change } : item))

function RenameList({ title, items, onChange }: {
  title: string
  items: Choice[]
  onChange: (items: Choice[]) => void
}) {
  const [find, setFind] = useState('')
  const [replacement, setReplacement] = useState('')
  const all = items.every((item) => item.include)
  return (
    <fieldset>
      <legend>{title}</legend>
      <div className="replace">
        <input
          aria-label={`Text to find in ${title}`} placeholder="Find"
          value={find} onChange={(e) => setFind(e.target.value)}
        />
        <input
          aria-label={`Replacement text in ${title}`} placeholder="Replace with"
          value={replacement} onChange={(e) => setReplacement(e.target.value)}
        />
        <button
          disabled={!find}
          onClick={() =>
            onChange(items.map((c) => ({ ...c, name: c.name.replaceAll(find, replacement) })))}
        >
          Replace
        </button>
        <button onClick={() => onChange(items.map((c) => ({ ...c, include: !all })))}>
          {all ? 'None' : 'All'}
        </button>
      </div>
      <div className="choices">
        {items.map((item, i) => (
          <div key={item.original}>
            <input
              type="checkbox" aria-label={`Import ${item.original}`} checked={item.include}
              onChange={(e) => onChange(replaceAt(items, i, { include: e.target.checked }))}
            />
            <input
              aria-label={`Name for ${item.original}`} title={item.original}
              value={item.name} disabled={!item.include}
              onChange={(e) => onChange(replaceAt(items, i, { name: e.target.value }))}
            />
          </div>
        ))}
      </div>
    </fieldset>
  )
}

export function ImportDialog({ found, onClose, onImported }: {
  found: CsvInspection
  onClose: () => void
  onImported: (project: Project) => void
}) {
  const [samples, setSamples] = useState(() =>
    found.samples.map((s) => ({ ...s, include: true, group: '1', annotation: '' })))
  const [positions, setPositions] = useState(found.positions)
  const [cellTypes, setCellTypes] = useState(() => choices(found.cell_types))
  const [channels, setChannels] = useState(() => choices(found.channels))
  const [fill, setFill] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const used = Object.values(positions)
  const included = samples.filter((s) => s.include)

  const submit = async () => {
    const odd = included.find((s) => !s.group.trim() || !Number.isInteger(Number(s.group)))
    if (odd) return setError(`The group of ${odd.name} should be a whole number`)
    setBusy(true)
    setError(null)
    try {
      onImported(await importCsv({
        path: found.path,
        samples: included.map(({ path, name, group, annotation }) => ({
          path, name, group: Number(group), annotation: annotation.trim() ? Number(annotation) : null,
        })),
        cell_types: chosen(cellTypes),
        channels: chosen(channels.filter((c) => !used.includes(c.original))),
        positions,
        missing_value: fill.trim() ? Number(fill) : null,
      }))
    } catch (reason) {
      setError(describeError(reason))
      setBusy(false)
    }
  }

  return (
    <Modal title="Import CSV files" onClose={onClose}>
      <div className="import">
        {found.warnings.length > 0 && (
          <details className="warnings" open>
            <summary>{found.warnings.length === 1 ? '1 thing' : `${found.warnings.length} things`} to check</summary>
            <ul>{found.warnings.map((w) => <li key={w}>{w}</li>)}</ul>
          </details>
        )}
        <fieldset>
          <legend>Samples</legend>
          <table>
            <thead>
              <tr><th /><th>Name</th><th>Group</th><th>Value</th><th>Files</th></tr>
            </thead>
            <tbody>
              {samples.map((sample, i) => {
                const change = (values: Partial<typeof sample>) =>
                  setSamples(replaceAt(samples, i, values))
                return (
                  <tr key={sample.path}>
                    <td>
                      <input
                        type="checkbox" aria-label={`Import sample ${found.samples[i].name}`}
                        checked={sample.include}
                        onChange={(e) => change({ include: e.target.checked })}
                      />
                    </td>
                    <td>
                      <input
                        aria-label={`Name of sample ${found.samples[i].name}`} value={sample.name}
                        onChange={(e) => change({ name: e.target.value })}
                      />
                    </td>
                    <td>
                      <input
                        type="number" step="1" aria-label={`Group of ${found.samples[i].name}`}
                        value={sample.group} onChange={(e) => change({ group: e.target.value })}
                      />
                    </td>
                    <td>
                      <input
                        type="number" step="any"
                        placeholder="Not entered" aria-label={`Value of ${found.samples[i].name}`}
                        value={sample.annotation}
                        onChange={(e) => change({ annotation: e.target.value })}
                      />
                    </td>
                    <td>{sample.n_files}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
          <p className="hint">A value can be anything you measured for the whole sample. Leave it blank if you have none.</p>
        </fieldset>
        <fieldset>
          <legend>Position in the tissue</legend>
          <div className="positions">
            {AXES.map((axis) => (
              <label key={axis}>
                {axis}
                <select
                  value={positions[axis] ?? ''}
                  onChange={(e) => setPositions({ ...positions, [axis]: e.target.value || null })}
                >
                  <option value="">{axis === 'Z' ? 'None (flat sample)' : 'Choose…'}</option>
                  {found.channels.map((c) => <option key={c}>{c}</option>)}
                </select>
              </label>
            ))}
            <label>
              Fill blank values with
              <input
                type="number" step="any" placeholder="Leave blank"
                value={fill} onChange={(e) => setFill(e.target.value)}
              />
            </label>
          </div>
        </fieldset>
        <div className="columns">
          <RenameList title="Cell types" items={cellTypes} onChange={setCellTypes} />
          <RenameList
            title="Channels"
            items={channels.filter((c) => !used.includes(c.original))}
            onChange={(items) => {
              const byName = new Map(items.map((c) => [c.original, c]))
              setChannels(channels.map((c) => byName.get(c.original) ?? c))
            }}
          />
        </div>
      </div>
      {error && <p role="alert">{error}</p>}
      <footer>
        <button onClick={onClose} disabled={busy}>Cancel</button>
        <button
          className="primary" onClick={submit}
          disabled={busy || !included.length || !positions.X || !positions.Y}
        >
          {busy ? 'Importing…' : `Import ${included.length} ${included.length === 1 ? 'sample' : 'samples'}`}
        </button>
      </footer>
    </Modal>
  )
}
