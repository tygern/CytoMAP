import { lazy, Suspense, useEffect, useState } from 'react'
import {
  describeError, fetchJob, fetchProject, importFlowJo, inspectCsv, listAnalyses, openProject,
  saveProject, type Analysis, type CsvInspection, type FileEntry, type Job, type Project,
} from './api'
import { AnalysisForm } from './AnalysisForm'
import { Explorer } from './Explorer'
import { FileBrowser } from './FileBrowser'
import { ImportDialog } from './ImportDialog'
import { SampleTable } from './SampleTable'
import { SharedDrawing } from './SharedDrawing'

// The chart library is large, so load it only when there is a result to show.
const JobView = lazy(() => import('./Results').then((m) => ({ default: m.JobView })))

/** The usual order of work. Anything else, such as an extension, comes after. */
const SECTIONS = [
  'Neighbourhoods and regions', 'Regions', 'Statistics', 'Plots', 'Distances and patterns',
  'Surfaces and random cells', 'Cell types and channels', 'Samples', 'Advanced', 'Export',
]
const place = (section: string) => (SECTIONS.includes(section) ? SECTIONS.indexOf(section) : SECTIONS.length)

const fileName = (path: string) => path.split(/[\\/]/).at(-1)!.replace(/\.cytomap$/, '')

interface Tab { id: number; kind: 'plot' | 'form' | 'job'; title: string; analysis?: Analysis; job?: Job }
let nextTab = 1
const newPlot = (): Tab => ({ id: nextTab, kind: 'plot', title: `Plot ${nextTab++}` })

export default function App() {
  const [project, setProject] = useState<Project | null>(null)
  const [analyses, setAnalyses] = useState<Analysis[]>([])
  const [tabs, setTabs] = useState<Tab[]>(() => [newPlot()])
  const [active, setActive] = useState(tabs[0].id)
  const [browsing, setBrowsing] = useState<'open' | 'save' | null>(null)
  const [managing, setManaging] = useState(false)
  const [inspection, setInspection] = useState<CsvInspection | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [notes, setNotes] = useState<string[]>([])

  /** Opening or changing the workspace may bring notes, which stay until they are dismissed. */
  const update = (next: Project) => {
    setProject(next)
    if (next.warnings.length) setNotes(next.warnings)
  }

  useEffect(() => {
    const abort = new AbortController()
    const failed = (reason: unknown) => { if (!abort.signal.aborted) setError(describeError(reason)) }
    fetchProject(abort.signal).then(update, failed)
    listAnalyses().then((found) => { if (!abort.signal.aborted) setAnalyses(found) }, failed)
    return () => abort.abort()
  }, [])

  const running = tabs.find((t) => t.job?.status === 'running')?.job?.id
  useEffect(() => {
    if (running === undefined) return
    let current = true
    let timer = 0
    const check = async () => {
      try {
        const job = await fetchJob(running)
        // Get the new samples first, so that the result never refers to something unknown.
        if (job.status !== 'running') {
          const next = await fetchProject()
          if (current) setProject(next)
        }
        if (!current) return
        setTabs((all) => all.map((t) => (t.job?.id === running ? { ...t, job } : t)))
        if (job.status === 'running') timer = window.setTimeout(() => void check(), 300)
      } catch (reason) {
        if (!current) return
        setError(describeError(reason))
        timer = window.setTimeout(() => void check(), 2000)
      }
    }
    void check()
    return () => { current = false; clearTimeout(timer) }
  }, [running])

  useEffect(() => {
    if (!project?.unsaved) return
    const warn = (event: BeforeUnloadEvent) => event.preventDefault()
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [project?.unsaved])

  const add = (tab: Tab) => { setTabs((all) => [...all, tab]); setActive(tab.id) }
  const close = (id: number) => {
    const left = tabs.filter((t) => t.id !== id)
    const next = left.length ? left : [newPlot()]
    setTabs(next)
    if (id === active) setActive(next.at(-1)!.id)
  }

  const open = async (entry: FileEntry) => {
    if (entry.kind === 'workspace') {
      const discard = 'Your unsaved changes will be lost. Open this workspace anyway?'
      if (project?.unsaved && !window.confirm(discard)) throw new Error('Not opened')
      setNotes([])
      update(await openProject(entry.path))
      const plot = newPlot()
      setTabs([plot])
      setActive(plot.id)
    } else if (entry.kind === 'flowjo') {
      update(await importFlowJo(entry.path))
    } else {
      setInspection(await inspectCsv(entry.path))
    }
    setBrowsing(null)
  }

  const save = async (folder: string, name: string, overwrite: boolean) => {
    update(await saveProject({ folder, name, overwrite }))
    setBrowsing(null)
  }

  const ready = project !== null && project.samples.length > 0
  const sections = [...new Set(analyses.map((a) => a.section))].toSorted((a, b) => place(a) - place(b))
  return (
    <div className="app">
      <header className="top">
        <h1>CytoMAP</h1>
        <button onClick={() => setBrowsing('open')}>Open…</button>
        <button onClick={() => setBrowsing('save')} disabled={!ready}>Save…</button>
        <button onClick={() => setManaging(true)} disabled={!ready}>Samples…</button>
        {ready && (
          <p className="workspace">
            {project.path ? fileName(project.path) : 'New workspace'}
            {project.unsaved && ' (not saved)'}
          </p>
        )}
        {ready && <div className="menus">{sections.map((section) => (
          <select
            key={section} value="" aria-label={section}
            onChange={(e) => {
              const analysis = analyses.find((a) => a.id === e.target.value)!
              add({ id: nextTab++, kind: 'form', title: analysis.title, analysis })
            }}
          >
            <option value="" hidden>{section}</option>
            {analyses.filter((a) => a.section === section).map((a) => (
              <option key={a.id} value={a.id}>{a.title}</option>
            ))}
          </select>
        ))}</div>}
      </header>
      {error && (
        <p role="alert" className="banner">
          {error} <button onClick={() => setError(null)} aria-label="Dismiss">✕</button>
        </p>
      )}
      {notes.length > 0 && (
        <details className="banner warnings">
          <summary>
            {notes.length === 1 ? '1 note' : `${notes.length} notes`} about your data
            <button aria-label="Dismiss notes" onClick={(e) => { e.preventDefault(); setNotes([]) }}>✕</button>
          </summary>
          <ul>{notes.map((note, i) => <li key={i}>{note}</li>)}</ul>
        </details>
      )}
      {ready ? (
        <>
          <nav className="tabs" role="tablist">
            {tabs.map((tab) => (
              <div key={tab.id} className={tab.id === active ? 'tab active' : 'tab'}>
                <button role="tab" aria-selected={tab.id === active} onClick={() => setActive(tab.id)}>
                  {tab.title}{tab.job?.status === 'running' && ' …'}
                </button>
                <button aria-label={`Close ${tab.title}`} onClick={() => close(tab.id)}>✕</button>
              </div>
            ))}
            <button onClick={() => add(newPlot())}>+ New plot</button>
          </nav>
          <SharedDrawing />
          <main>
            {tabs.map((tab) => (
              // Other tabs stay alive but hidden, so that nothing is lost when switching.
              <div key={tab.id} className="pane" hidden={tab.id !== active}>
                {tab.kind === 'plot' && <Explorer project={project} onProject={update} onError={setError} showing={tab.id === active} />}
                {tab.kind === 'form' && (
                  <AnalysisForm
                    analysis={tab.analysis!} project={project}
                    onStarted={(job) => setTabs((all) =>
                      all.map((t) => (t.id === tab.id ? { ...t, kind: 'job', job } : t)))}
                  />
                )}
                {tab.kind === 'job' && (
                  <>
                    {tab.job!.status !== 'running' && (
                      <button
                        className="again"
                        onClick={() => setTabs((all) => all.map((t) => (t.id === tab.id ? { ...t, kind: 'form' } : t)))}
                      >
                        Change settings
                      </button>
                    )}
                    <Suspense fallback={<p className="loading">Loading…</p>}><JobView job={tab.job!} /></Suspense>
                  </>
                )}
              </div>
            ))}
          </main>
        </>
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
      {managing && ready && (
        <SampleTable project={project} onProject={update} onClose={() => setManaging(false)} />
      )}
      {inspection && (
        <ImportDialog
          found={inspection}
          onClose={() => setInspection(null)}
          onImported={(updated) => { update(updated); setInspection(null) }}
        />
      )}
    </div>
  )
}
