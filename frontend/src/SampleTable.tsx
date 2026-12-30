import { useState } from 'react'
import { describeError, editSample, importModels, orderSamples, removeDrawing, removeModel, removeSample, removeSurface, editChannel, type Project } from './api'
import { FileBrowser } from './FileBrowser'
import { Modal } from './Modal'
import { key, NumberInput } from './widgets'

/** Everything in the workspace, for renaming, ordering, counting and removing. */
export function SampleTable({ project, onProject, onClose }: {
  project: Project
  onProject: (project: Project) => void
  onClose: () => void
}) {
  const [error, setError] = useState<string | null>(null)
  const [importing, setImporting] = useState(false)
  const act = async (action: Promise<Project>) => {
    setError(null)
    try { onProject(await action) } catch (reason) { setError(describeError(reason)) }
  }
  const remove = (what: string, action: () => Promise<Project>) => {
    if (window.confirm(`Remove ${what}?`)) void act(action())
  }
  const { samples } = project
  const ids = samples.map((s) => s.id)
  const types = [...new Map(samples.flatMap((s) => s.gates.map((g) => [key(g.path), g.path])))]
  const total = (id: string, which = samples) =>
    which.reduce((n, s) => n + (s.gates.find((g) => key(g.path) === id)?.count ?? 0), 0)
  const cells = samples.reduce((n, s) => n + s.n_cells, 0)
  const made = [...new Set(samples.flatMap((s) => s.channels))].filter((c) => !['X', 'Y', 'Z'].includes(c))
  return (
    <Modal title="Samples and contents" onClose={onClose}>
      <div className="import">
        {error && <p role="alert">{error}</p>}
        <fieldset>
          <legend>Samples</legend>
          <table>
            <thead><tr><th>Name</th><th>Group</th><th>Value</th><th>Cells</th><th /></tr></thead>
            <tbody>
              {samples.map((s, i) => (
                <tr key={s.id}>
                  <td>
                    <input
                      aria-label={`Name of ${s.name}`} defaultValue={s.name} key={s.name}
                      onKeyDown={(e) => e.key === 'Enter' && e.currentTarget.blur()}
                      onBlur={(e) => e.target.value !== s.name && void act(editSample(s.id, { name: e.target.value }))}
                    />
                  </td>
                  <td><NumberInput label={`Group of ${s.name}`} settled value={s.group} onChange={(group) => (group !== null && Number.isInteger(group) ? void act(editSample(s.id, { group })) : setError('Groups are whole numbers'))} /></td>
                  <td><NumberInput label={`Value of ${s.name}`} settled placeholder="Not entered" value={s.annotation} onChange={(annotation) => void act(editSample(s.id, { annotation }))} /></td>
                  <td>{s.n_cells.toLocaleString()}</td>
                  <td>
                    <button
                      aria-label={`Move ${s.name} up`} disabled={i === 0}
                      onClick={() => void act(orderSamples(ids.map((id, j) => (j === i - 1 ? ids[i] : j === i ? ids[i - 1] : id))))}
                    >
                      ↑
                    </button>
                    <button aria-label={`Remove ${s.name} from the workspace`} onClick={() => remove(`${s.name} from this workspace`, () => removeSample(s.id))}>✕</button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="hint">A value can be anything you measured for the whole sample, such as tumour growth. Leave it blank if you have none.</p>
          <button onClick={() => void act(orderSamples(samples.toSorted((a, b) => a.group - b.group).map((s) => s.id)))}>
            Sort by group
          </button>
        </fieldset>
        <fieldset>
          <legend>Cell types</legend>
          <table className="numbers">
            <thead><tr><th>Cell type</th><th>Cells</th><th>% of parent</th>{samples.map((s) => <th key={s.id}>{s.name}</th>)}</tr></thead>
            <tbody>
              {types.map(([id, path]) => {
                const parent = path.length > 1 && types.some(([p]) => p === key(path.slice(0, -1)))
                  ? total(key(path.slice(0, -1))) : cells
                return (
                  <tr key={id}>
                    <td style={{ paddingLeft: (path.length - 1) * 14 }}>{path.at(-1)}</td>
                    <td>{total(id).toLocaleString()}</td>
                    <td>{parent ? ((100 * total(id)) / parent).toFixed(1) : '–'}</td>
                    {samples.map((s) => <td key={s.id}>{total(id, [s]).toLocaleString()}</td>)}
                  </tr>
                )
              })}
            </tbody>
          </table>
        </fieldset>
        <fieldset>
          <legend>Regions and clusters</legend>
          {project.models.map((m) => (
            <details key={m.name}>
              <summary>
                {m.name}: {m.n_clusters}, {m.algorithm}
                <button onClick={(e) => { e.preventDefault(); remove(`${m.name} from every sample`, () => removeModel(m.name)) }}>Remove</button>
              </summary>
              <dl>
                {Object.entries(m.settings).map(([name, value]) => (
                  <div key={name}><dt>{name.replaceAll('_', ' ')}</dt><dd>{describe(value)}</dd></div>
                ))}
              </dl>
            </details>
          ))}
          <button onClick={() => setImporting(true)}>Add regions from another workspace…</button>
        </fieldset>
        <fieldset>
          <legend>Surfaces, drawings and channels</legend>
          <div className="tags">
            {samples.flatMap((s) => s.surfaces.map((x) => (
              <button key={`${s.id}/${x.name}`} onClick={() => remove(`the surface ${x.name} from ${s.name}`, () => removeSurface(s.id, x.name))}>{s.name}: {x.name} ✕</button>
            )))}
            {Object.keys(project.drawings).map((d) => (
              <button key={d} onClick={() => remove(`the drawing ${d}`, () => removeDrawing(d))}>{d} ✕</button>
            ))}
            {made.map((name) => (
              <button
                key={name}
                onClick={() => {
                  const next = window.prompt(`New name for ${name}. Clear the name to delete the channel.`, name)
                  if (next === null || next === name) return
                  if (!next.trim() && !window.confirm(`Delete ${name} from every sample?`)) return
                  void act(editChannel({
                    samples: samples.filter((s) => s.channels.includes(name)).map((s) => s.id), data: 'cells', name, new_name: next.trim() || null,
                  }))
                }}
              >
                {name} ✎
              </button>
            ))}
          </div>
        </fieldset>
      </div>
      {importing && (
        <FileBrowser
          mode="workspace" onClose={() => setImporting(false)}
          onOpen={async (entry) => { onProject(await importModels(entry.path)); setImporting(false) }}
        />
      )}
    </Modal>
  )
}

function describe(value: unknown): string {
  if (Array.isArray(value)) return value.map(describe).join(', ') || '–'
  if (value && typeof value === 'object') {
    const { path, name, weight } = value as { path?: string[]; name?: string; weight?: number }
    return `${path?.join('/') ?? name ?? JSON.stringify(value)}${weight !== undefined && weight !== 1 ? ` × ${weight}` : ''}`
  }
  return String(value) || '–'
}
