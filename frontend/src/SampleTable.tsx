import { useLayoutEffect, useRef, useState } from 'react'
import { describeError, editSample, importModels, orderSamples, removeDrawing, removeModel, removeSample, removeSurface, editChannel, type Project, type Sample, type SampleChange } from './api'
import { edit, Outdated, type Chosen } from './edits'
import { FileBrowser } from './FileBrowser'
import { Modal } from './Modal'
import { asTree, key, outdatedNote, readNumber, SavedInput } from './widgets'

/** Everything in the workspace, for renaming, ordering, counting and removing. */
export function SampleTable({ project, onProject, onClose }: {
  project: Project
  onProject: (project: Project) => void
  onClose: () => void
}) {
  const [error, setError] = useState<string | null>(null)
  const [importing, setImporting] = useState(false)
  /** What people typed that is not saved, by sample and field. It stays in its box. */
  const [unsaved, setUnsaved] = useState<Record<string, { id: number; name: string; what: string; typed: string }>>({})
  const waiting = useRef(new Set<Promise<boolean>>())
  const newest = useRef(project)
  useLayoutEffect(() => { newest.current = project }, [project])
  /** Make a change. Answers whether it was made. `what` was typed, and stays if not. */
  const act = (action: (revision: number) => Promise<Project>, what?: string, about?: Chosen, seen = project) => {
    const work = async () => {
      setError(null)
      try {
        newest.current = await edit(seen, action, { about })
        onProject(newest.current)
        return true
      } catch (reason) {
        if (reason instanceof Outdated) onProject(reason.project)
        setError(`${what ? `${what} was not changed. ` : ''}${describeError(reason)}`)
        return false
      }
    }
    const done = work()
    waiting.current.add(done)
    void done.finally(() => waiting.current.delete(done))
    return done
  }
  /** A box for something about a sample. `read` makes the change from what was typed, or says why it cannot. */
  const box = (s: Sample, field: string, what: string, label: string, value: number | string | null, read: (typed: string) => SampleChange | string) => (
    <SavedInput
      key={`${s.id}/${field}`} label={label} number={field !== 'name'} value={String(value ?? '')} placeholder={field === 'annotation' ? 'Not entered' : undefined}
      save={async (typed) => {
        const change = read(typed)
        if (typeof change !== 'string') return act((revision) => editSample(s.id, { ...change, revision }), `${what} of ${s.name}`)
        setError(`${what} of ${s.name} was not changed. ${change}`)
        return false
      }}
      onTyped={(typed) => {
        if (typed === null) setError(null)
        setUnsaved((all) => {
          const { [`${s.id}/${field}`]: _, ...others } = all
          return typed === null ? others : { ...others, [`${s.id}/${field}`]: { id: s.id, name: s.name, what, typed } }
        })
      }}
    />
  )
  /** Leaving a box saves it, so wait to hear whether everything worked. */
  const settled = async () => {
    while (waiting.current.size) {
      if ((await Promise.all(waiting.current)).includes(false)) return false
      // Something typed meanwhile may be sent next.
      await new Promise((next) => { setTimeout(next) })
    }
    return true
  }
  const close = async () => { if (await settled()) leaving.current() }
  const sort = async () => {
    if (!await settled()) return
    const { current: now } = newest
    void act((revision) => orderSamples(now.samples.toSorted((a, b) => a.group - b.group).map((s) => s.id), revision), undefined, undefined, now)
  }
  /** Asks about what is still not saved by the time that everything has been answered. */
  const leaving = useRef(() => {})
  const listed = (left: { id: number; name: string; what: string; typed: string }[]) => left.map(({ id, name, what, typed }) =>
    `${what} of ${project.samples.find((s) => s.id === id)?.name ?? name} (${typed || 'nothing'})`).join(', ')
  useLayoutEffect(() => {
    leaving.current = () => {
      const left = Object.values(unsaved)
      if (!left.length || window.confirm(`${listed(left)} was not saved. Close anyway?`)) onClose()
    }
  })
  /** Typed for samples that are gone, so there is no box to keep it in. */
  const orphaned = Object.values(unsaved).filter(({ id }) => !project.samples.some((s) => s.id === id))
  const remove = (what: string, action: (revision: number) => Promise<Project>, about: Chosen) => {
    if (window.confirm(`Remove ${what}?`)) void act(action, undefined, about)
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
        {orphaned.length > 0 && (
          <p role="alert">{listed(orphaned)} was not saved, because the sample is gone.</p>
        )}
        <fieldset>
          <legend>Samples</legend>
          <table>
            <thead><tr><th>Name</th><th>Group</th><th>Value</th><th>µm per unit</th><th>Cells</th><th /></tr></thead>
            <tbody>
              {samples.map((s, i) => (
                <tr key={s.id}>
                  <td>{box(s, 'name', 'The name', `Name of ${s.name}`, s.name, (name) => ({ name }))}</td>
                  <td>
                    {box(s, 'group', 'The group', `Group of ${s.name}`, s.group, (typed) => {
                      const group = readNumber(typed)
                      return group !== null && Number.isInteger(group) ? { group } : 'Groups are whole numbers'
                    })}
                  </td>
                  <td>
                    {box(s, 'annotation', 'The value', `Value of ${s.name}`, s.annotation, (typed) => {
                      const annotation = readNumber(typed)
                      return Number.isNaN(annotation) ? 'Write numbers like 12.5' : { annotation }
                    })}
                  </td>
                  <td>
                    {box(s, 'microns', 'µm per unit', `Micrometres in one unit of ${s.name}`, s.microns, (typed) => {
                      const microns = readNumber(typed)
                      return microns !== null && microns > 0 ? { microns } : 'It should be a number more than zero, such as 0.5'
                    })}
                  </td>
                  <td>{s.n_cells.toLocaleString()}</td>
                  <td>
                    <button
                      aria-label={`Move ${s.name} up`} disabled={i === 0}
                      onClick={() => void act((revision) => orderSamples(ids.map((id, j) => (j === i - 1 ? ids[i] : j === i ? ids[i - 1] : id)), revision))}
                    >
                      ↑
                    </button>
                    <button aria-label={`Remove ${s.name} from the workspace`} onClick={() => remove(`${s.name} from this workspace`, (revision) => removeSample(s.id, revision), { samples: [s.id] })}>✕</button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="hint">A value can be anything you measured for the whole sample, such as tumour growth. Leave it blank if you have none.</p>
          <p className="hint">µm per unit is how many micrometres there are in one unit of the positions. It only affects areas, volumes and densities. Distances and radii stay in the units of the positions.</p>
          <button onClick={() => void sort()}>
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
                <button onClick={(e) => { e.preventDefault(); remove(`${m.name} from every sample`, (revision) => removeModel(m.name, revision), { models: [m.name] }) }}>Remove</button>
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
              <button key={`${s.id}/${x.name}`} onClick={() => remove(`the surface ${x.name} from ${s.name}`, (revision) => removeSurface(s.id, x.name, revision), { samples: [s.id] })}>{s.name}: {x.name} ✕</button>
            )))}
            {Object.keys(project.drawings).map((d) => (
              <button key={d} onClick={() => remove(`the drawing ${d}`, (revision) => removeDrawing(d, revision), { drawings: [d] })}>{d} ✕</button>
            ))}
            {made.map((name) => (
              <button
                key={name}
                onClick={() => {
                  const next = window.prompt(`New name for ${name}. Clear the name to delete the channel.`, name)
                  if (next === null || next === name) return
                  if (!next.trim() && !window.confirm(`Delete ${name} from every sample?`)) return
                  const having = samples.filter((s) => s.channels.includes(name)).map((s) => s.id)
                  void act(
                    (revision) => editChannel({ samples: having, data: 'cells', name, new_name: next.trim() || null, revision }),
                    `The name of ${name} (${next.trim() || 'nothing'})`, { samples: having },
                  )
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
