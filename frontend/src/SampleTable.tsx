import { useRef, useState } from 'react'
import { describeError, editSample, importModels, orderSamples, removeDrawing, removeModel, removeSample, removeSurface, editChannel, type Project } from './api'
import { edit, Outdated } from './edits'
import { FileBrowser } from './FileBrowser'
import { Modal } from './Modal'
import { asTree, key, NumberInput, outdatedNote } from './widgets'

/** Everything in the workspace, for renaming, ordering, counting and removing. */
export function SampleTable({ project, onProject, onClose }: {
  project: Project
  onProject: (project: Project) => void
  onClose: () => void
}) {
  const [error, setError] = useState<string | null>(null)
  const [importing, setImporting] = useState(false)
  /** What people typed that is not saved. It stays in its box. */
  const unsaved = useRef(new Set<string>())
  const waiting = useRef(new Set<Promise<boolean>>())
  const refuse = (typed: string, reason: string) => {
    unsaved.current.add(typed)
    setError(`${typed} was not changed. ${reason}`)
    return Promise.resolve(false)
  }
  /** Make a change, perhaps to something `typed`. Answers whether it was made. */
  const act = (action: (revision: number) => Promise<Project>, typed?: string) => {
    const work = async () => {
      setError(null)
      try {
        onProject(await edit(project.revision, action))
        if (typed) unsaved.current.delete(typed)
        return true
      } catch (reason) {
        if (reason instanceof Outdated) onProject(reason.project)
        if (typed) return refuse(typed, describeError(reason))
        setError(describeError(reason))
        return false
      }
    }
    const done = work()
    waiting.current.add(done)
    void done.finally(() => waiting.current.delete(done))
    return done
  }
  const close = async () => {
    // Leaving a box saves it, so find out whether that worked before hiding the answer.
    if ((await Promise.all(waiting.current)).includes(false)) return
    if (unsaved.current.size && !window.confirm(`${[...unsaved.current].join(', ')} was not changed. Close anyway?`)) return
    onClose()
  }
  const remove = (what: string, action: (revision: number) => Promise<Project>) => {
    if (window.confirm(`Remove ${what}?`)) void act(action)
  }
  const { samples } = project
  const ids = samples.map((s) => s.id)
  const types = asTree([...new Map(samples.flatMap((s) => s.gates.map((g) => [key(g.path), g.path]))).values()])
    .map((path) => [key(path), path] as const)
  const countIn = (s: Project['samples'][number], id: string) => s.gates.find((g) => key(g.path) === id)?.count
  const sum = (numbers: number[]) => numbers.reduce((all, n) => all + n, 0)
  const made = [...new Set(samples.flatMap((s) => s.channels))].filter((c) => !['X', 'Y', 'Z'].includes(c))
  return (
    <Modal title="Samples and contents" onClose={() => void close()}>
      <div className="import">
        {error && <p role="alert">{error}</p>}
        <fieldset>
          <legend>Samples</legend>
          <table>
            <thead><tr><th>Name</th><th>Group</th><th>Value</th><th>µm per unit</th><th>Cells</th><th /></tr></thead>
            <tbody>
              {samples.map((s, i) => (
                <tr key={s.id}>
                  <td>
                    <input
                      aria-label={`Name of ${s.name}`} defaultValue={s.name} key={s.name}
                      onKeyDown={(e) => e.key === 'Enter' && e.currentTarget.blur()}
                      onBlur={({ target: { value: name } }) => {
                        const typed = `The name of ${s.name}`
                        if (name !== s.name || unsaved.current.has(typed)) void act((revision) => editSample(s.id, { name, revision }), typed)
                      }}
                    />
                  </td>
                  <td><NumberInput label={`Group of ${s.name}`} settled strict value={s.group} onChange={(group) => (group !== null && Number.isInteger(group) ? act((revision) => editSample(s.id, { group, revision }), `The group of ${s.name}`) : refuse(`The group of ${s.name}`, 'Groups are whole numbers'))} /></td>
                  <td><NumberInput label={`Value of ${s.name}`} settled strict placeholder="Not entered" value={s.annotation} onChange={(annotation) => (Number.isNaN(annotation) ? refuse(`The value of ${s.name}`, 'Write numbers like 12.5') : act((revision) => editSample(s.id, { annotation, revision }), `The value of ${s.name}`))} /></td>
                  <td>
                    <NumberInput
                      label={`Micrometres in one unit of ${s.name}`} settled strict value={s.microns}
                      onChange={(microns) => (microns !== null && microns > 0
                        ? act((revision) => editSample(s.id, { microns, revision }), `µm per unit of ${s.name}`)
                        : refuse(`µm per unit of ${s.name}`, 'It should be a number more than zero, such as 0.5'))}
                    />
                  </td>
                  <td>{s.n_cells.toLocaleString()}</td>
                  <td>
                    <button
                      aria-label={`Move ${s.name} up`} disabled={i === 0}
                      onClick={() => void act((revision) => orderSamples(ids.map((id, j) => (j === i - 1 ? ids[i] : j === i ? ids[i - 1] : id)), revision))}
                    >
                      ↑
                    </button>
                    <button aria-label={`Remove ${s.name} from the workspace`} onClick={() => remove(`${s.name} from this workspace`, (revision) => removeSample(s.id, revision))}>✕</button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="hint">A value can be anything you measured for the whole sample, such as tumour growth. Leave it blank if you have none.</p>
          <p className="hint">µm per unit is how many micrometres there are in one unit of the positions. It only affects areas, volumes and densities. Distances and radii stay in the units of the positions.</p>
          <button onClick={() => void act((revision) => orderSamples(samples.toSorted((a, b) => a.group - b.group).map((s) => s.id), revision))}>
            Sort by group
          </button>
        </fieldset>
        <fieldset>
          <legend>Cell types</legend>
          <table className="numbers">
            <thead><tr><th>Cell type</th><th>Cells</th><th>% of parent</th>{samples.map((s) => <th key={s.id}>{s.name}</th>)}</tr></thead>
            <tbody>
              {types.map(([id, path]) => {
                // Samples without this type were never asked, which is different from having no such cells.
                const having = samples.filter((s) => countIn(s, id) !== undefined)
                const total = sum(having.map((s) => countIn(s, id)!))
                const parent = sum(having.map((s) => countIn(s, key(path.slice(0, -1))) ?? s.n_cells))
                return (
                  <tr key={id}>
                    <td style={{ paddingLeft: (path.length - 1) * 14 }}>
                      {path.at(-1)}
                      {having.length < samples.length && <small> in {having.length} of {samples.length} samples</small>}
                    </td>
                    <td>{total.toLocaleString()}</td>
                    <td>{parent ? ((100 * total) / parent).toFixed(1) : '–'}</td>
                    {samples.map((s) => <td key={s.id}>{countIn(s, id)?.toLocaleString() ?? '–'}</td>)}
                  </tr>
                )
              })}
            </tbody>
          </table>
          {types.some(([id]) => samples.some((s) => countIn(s, id) === undefined)) && (
            <p className="hint">– means that a sample does not have the cell type. Its cells are left out of the percentage.</p>
          )}
        </fieldset>
        <fieldset>
          <legend>Regions and clusters</legend>
          {project.models.map((m) => (
            <details key={m.name}>
              <summary>
                {m.name}: {m.n_clusters}, {m.algorithm}{m.outdated && ' (out of date)'}
                <button onClick={(e) => { e.preventDefault(); remove(`${m.name} from every sample`, (revision) => removeModel(m.name, revision)) }}>Remove</button>
              </summary>
              {m.outdated && <p className="hint">{outdatedNote(m)}</p>}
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
          {samples.flatMap((s) => s.warnings).map((warning) => <p key={warning} className="hint">{warning}</p>)}
          <div className="tags">
            {samples.flatMap((s) => s.surfaces.map((x) => (
              <button key={`${s.id}/${x.name}`} onClick={() => remove(`the surface ${x.name} from ${s.name}`, (revision) => removeSurface(s.id, x.name, revision))}>{s.name}: {x.name} ✕</button>
            )))}
            {Object.keys(project.drawings).map((d) => (
              <button key={d} onClick={() => remove(`the drawing ${d}`, (revision) => removeDrawing(d, revision))}>{d} ✕</button>
            ))}
            {made.map((name) => (
              <button
                key={name}
                onClick={() => {
                  const next = window.prompt(`New name for ${name}. Clear the name to delete the channel.`, name)
                  if (next === null || next === name) return
                  if (!next.trim() && !window.confirm(`Delete ${name} from every sample?`)) return
                  void act((revision) => editChannel({
                    samples: samples.filter((s) => s.channels.includes(name)).map((s) => s.id), data: 'cells', name, new_name: next.trim() || null, revision,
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
          onOpen={async (entry) => { if (await act((revision) => importModels(entry.path, revision))) setImporting(false); else throw new Error('Nothing was added. Look at the samples again, then try again') }}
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
