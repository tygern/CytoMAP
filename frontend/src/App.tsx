import { useEffect, useState } from 'react'
import {
  describeError, fetchProject, importFlowJo, inspectCsv, openProject, removeSample, saveProject,
  type CsvInspection, type FileEntry, type Project,
} from './api'
import { FileBrowser } from './FileBrowser'
import { ImportDialog } from './ImportDialog'
import { SampleView } from './SampleView'

const fileName = (path: string) => path.split(/[\\/]/).at(-1)!.replace(/\.cytomap$/, '')

export default function App() {
  const [project, setProject] = useState<Project | null>(null)
  const [selected, setSelected] = useState<number | null>(null)
  const [browsing, setBrowsing] = useState<'open' | 'save' | null>(null)
  const [inspection, setInspection] = useState<CsvInspection | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const abort = new AbortController()
    fetchProject(abort.signal).then(setProject, (reason) => {
      if (!abort.signal.aborted) setError(describeError(reason))
    })
    return () => abort.abort()
  }, [])

  const open = async (entry: FileEntry) => {
    if (entry.kind === 'workspace') {
      const discard = 'Your unsaved changes will be lost. Open this workspace anyway?'
      if (project?.unsaved && !window.confirm(discard)) throw new Error('Not opened')
      setProject(await openProject(entry.path))
      setSelected(null)
    } else if (entry.kind === 'flowjo') {
      setProject(await importFlowJo(entry.path))
    } else {
      setInspection(await inspectCsv(entry.path))
    }
    setBrowsing(null)
  }

  const save = async (folder: string, name: string, overwrite: boolean) => {
    setProject(await saveProject({ folder, name, overwrite }))
    setBrowsing(null)
  }

  const remove = async (id: number, name: string) => {
    if (!window.confirm(`Remove ${name} from this workspace? Its original files are not touched.`))
      return
    try {
      setProject(await removeSample(id))
      setError(null)
    } catch (reason) {
      setError(describeError(reason))
    }
  }

  const sample = project?.samples.find((s) => s.id === selected) ?? project?.samples[0]

  return (
    <div className={sample ? 'layout' : 'layout empty'}>
      <aside>
        <h1>CytoMAP</h1>
        <div className="buttons">
          <button onClick={() => setBrowsing('open')}>Open…</button>
          <button onClick={() => setBrowsing('save')} disabled={!project?.samples.length}>
            Save…
          </button>
        </div>
        {project && project.samples.length > 0 && (
          <p className="workspace">
            {project.path ? fileName(project.path) : 'New workspace'}
            {project.unsaved && ' (not saved)'}
          </p>
        )}
        {error && <p role="alert">{error}</p>}
        {project && project.warnings.length > 0 && (
          <details className="warnings" open>
            <summary>{project.warnings.length} notes from import</summary>
            <ul>{project.warnings.map((w) => <li key={w}>{w}</li>)}</ul>
          </details>
        )}
        {sample && (
          <>
            <h2>Samples</h2>
            <ul className="samples">
              {project!.samples.map((s) => (
                <li key={s.id}>
                  <button aria-pressed={s.id === sample.id} onClick={() => setSelected(s.id)}>
                    <span>{s.name}</span><span>{s.n_cells.toLocaleString()}</span>
                  </button>
                  <button aria-label={`Remove ${s.name}`} onClick={() => void remove(s.id, s.name)}>
                    ✕
                  </button>
                </li>
              ))}
            </ul>
          </>
        )}
      </aside>
      {sample ? (
        <SampleView key={sample.id} sample={sample} />
      ) : (
        project && (
          <main className="welcome">
            <h2>Start with your data</h2>
            <p>
              Open a CytoMAP workspace or FlowJo file, or import a folder of CSV files with one file
              per cell type.
            </p>
            <button className="primary" onClick={() => setBrowsing('open')}>Choose files…</button>
          </main>
        )
      )}
      {browsing && (
        <FileBrowser
          mode={browsing} onClose={() => setBrowsing(null)} onOpen={open} onSave={save}
          initialName={project?.path ? fileName(project.path) : ''}
        />
      )}
      {inspection && (
        <ImportDialog
          found={inspection}
          onClose={() => setInspection(null)}
          onImported={(updated) => {
            // Show the first of the newly added samples.
            const known = new Set(project?.samples.map((s) => s.id))
            setSelected(updated.samples.find((s) => !known.has(s.id))?.id ?? null)
            setProject(updated)
            setInspection(null)
          }}
        />
      )}
    </div>
  )
}
