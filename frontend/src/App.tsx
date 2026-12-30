import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import {
  addProject, ApiError, cancelJob, describeError, fetchJob, fetchProject, importCsv, importFlowJo, inspectCsv, listAnalyses,
  openProject, saveProject, type Analysis, type CsvInspection, type FileEntry, type Job, type Project,
} from './api'
import { AnalysisForm, forgetSamples, type Submitted } from './AnalysisForm'
import { ask, edit, Outdated } from './edits'
import { Explorer } from './Explorer'
import { FileBrowser } from './FileBrowser'
import { ImportDialog } from './ImportDialog'
import { changeLook, TEXT_SIZES, THEMES, useLook, type Look } from './look'
import { Modal } from './Modal'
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

const HELP = {
  'Original CytoMAP guide': 'https://gitlab.com/gernerlab/cytomap/wikis/home/',
  'Laboratory website': 'https://cstoltzfus.com/',
}

const folderOf = (path: string) => path.replace(/[\\/][^\\/]*$/, '') || '/'
const fileName = (path: string) => path.split(/[\\/]/).at(-1)!.replace(/\.cytomap$/, '')

interface Tab { id: number; kind: 'plot' | 'form' | 'job'; title: string; analysis?: Analysis; job?: Job; submitted?: Submitted }
let nextTab = 1
const newPlot = (): Tab => ({ id: nextTab, kind: 'plot', title: `Plot ${nextTab++}` })

export default function App() {
  const [project, setProject] = useState<Project | null>(null)
  const [analyses, setAnalyses] = useState<Analysis[]>([])
  const [tabs, setTabs] = useState<Tab[]>(() => [newPlot()])
  const [active, setActive] = useState(tabs[0].id)
  const [browsing, setBrowsing] = useState<'open' | 'save' | null>(null)
  /** A workspace that could replace this one or be added to it. */
  const [choosing, setChoosing] = useState<FileEntry | null>(null)
  /** Analyses whose end has not been heard of. One runs at a time, but news of the last may still be on its way.
   * Kept apart from the tabs, so that closing one loses nothing. */
  const [unfinished, setUnfinished] = useState<number[]>([])
  const watched = useRef(new Set<number>())
  const look = useLook()
  const [managing, setManaging] = useState(false)
  const [inspection, setInspection] = useState<CsvInspection | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [notes, setNotes] = useState<string[]>([])

  const follow = (id: number) => {
    if (!watched.current.has(id)) setUnfinished((all) => (all.includes(id) ? all : [...all, id]))
  }
  /** Answers can arrive out of order, so never go back to an older one. */
  const hear = (next: Project) => setProject((now) => (now && next.revision < now.revision ? now : next))

  /** Opening or changing the workspace may bring notes, which stay until they are dismissed. */
  const update = (next: Project) => {
    hear(next)
    if (next.job) follow(next.job.id)
    if (next.warnings.length) setNotes(next.warnings)
  }

  useEffect(() => {
    const abort = new AbortController()
    const failed = (reason: unknown) => { if (!abort.signal.aborted) setError(describeError(reason)) }
    fetchProject(abort.signal).then((found) => {
      update(found)
      // The page may have been closed or loaded again while an analysis was running.
      const { job } = found
      if (!job) return
      const tab: Tab = { id: nextTab++, kind: 'job', title: job.title, job }
      setTabs((all) => [...all, tab])
      setActive(tab.id)
    }, failed)
    listAnalyses().then((found) => { if (!abort.signal.aborted) setAnalyses(found) }, failed)
    return () => abort.abort()
  }, [])

  useEffect(() => {
    for (const id of unfinished) {
      if (watched.current.has(id)) continue
      watched.current.add(id)
      const show = (job: Job) => setTabs((all) => all.map((t) => (t.job?.id === id ? { ...t, job } : t)))
      const finish = () => setUnfinished((all) => all.filter((other) => other !== id))
      const check = async () => {
        try {
          const job = await fetchJob(id)
          // Get the new samples first, so that the result never refers to something unknown.
          if (job.status !== 'running') hear(await fetchProject())
          show(job)
          if (job.status !== 'running') finish()
          else setTimeout(() => void check(), 300)
        } catch (reason) {
          if (reason instanceof ApiError && reason.status === 404) {
            setTabs((all) => all.map((t) => (t.job?.id === id ? { ...t, job: { ...t.job, status: 'failed', message: reason.message } } : t)))
            finish()
            return
          }
          setError(describeError(reason))
          setTimeout(() => void check(), 2000)
        }
      }
      void check()
    }
  }, [unfinished])

  useEffect(() => {
    if (!project?.unsaved && !unfinished.length) return
    const warn = (event: BeforeUnloadEvent) => event.preventDefault()
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [project?.unsaved, unfinished.length])

  const add = (tab: Tab) => { setTabs((all) => [...all, tab]); setActive(tab.id) }
  const close = (id: number) => {
    const job = tabs.find((t) => t.id === id)?.job
    if (job?.status === 'running') {
      if (!window.confirm(`${job.title} is still running. Stop it and close the tab?`)) return
      cancelJob(job.id).catch((reason) => setError(describeError(reason)))
    }
    const left = tabs.filter((t) => t.id !== id)
    const next = left.length ? left : [newPlot()]
    setTabs(next)
    if (id === active) setActive(next.at(-1)!.id)
  }

  /** If this page is behind, show how things are now, and leave people to choose again. */
  const upToDate = async <T,>(work: Promise<T>): Promise<T> => {
    try {
      return await work
    } catch (reason) {
      if (reason instanceof Outdated) hear(reason.project)
      throw reason
    }
  }
  const addTo = async (action: (revision: number) => Promise<Project>) =>
    update(await upToDate(edit(project!.revision, action)))

  const openInstead = async (entry: FileEntry) => {
    // People agree to lose only the changes that they can see.
    const { unsaved, revision: seen } = project!
    if (unsaved && !window.confirm('Your unsaved changes will be lost. Open this workspace anyway?')) return
    const next = await upToDate(ask(seen, (revision) => openProject(entry.path, unsaved, revision)))
    setNotes([])
    forgetSamples()
    update(next)
    const plot = newPlot()
    setTabs([plot])
    setActive(plot.id)
    setChoosing(null)
  }

  const open = async (entry: FileEntry) => {
    if (entry.kind === 'workspace') {
      if (project?.samples.length) setChoosing(entry)
      else await openInstead(entry)
    } else if (entry.kind === 'flowjo') {
      await addTo((revision) => importFlowJo(entry.path, revision))
    } else {
      setInspection(await inspectCsv(entry.path))
    }
    setBrowsing(null)
  }

  const save = async (folder: string, name: string, overwrite: boolean) => {
    update(await saveProject({ folder, name, overwrite, revision: project!.revision }))
    setBrowsing(null)
  }

  const analysisOf = (tab: Tab) => tab.analysis ?? analyses.find((a) => a.title === tab.title)
  const ready = project !== null && project.samples.length > 0
  const sections = [...new Set(analyses.map((a) => a.section))].toSorted((a, b) => place(a) - place(b))
  return (
    <div className="app">
      <header className="top">
        <h1>CytoMAP</h1>
        <button onClick={() => setBrowsing('open')}>Open…</button>
        <button onClick={() => setBrowsing('save')} disabled={!ready}>Save…</button>
        <button onClick={() => setManaging(true)} disabled={!ready}>Samples…</button>
        <select
          className="button" aria-label="View" value=""
          onChange={(e) => {
            const { value } = e.target
            changeLook(value in TEXT_SIZES ? { text: value as Look['text'] } : { theme: value as Look['theme'] })
          }}
        >
          <option value="" hidden>View</option>
          {[...THEMES, ...Object.keys(TEXT_SIZES)].map((name) => (
            <option key={name} value={name}>{[look.theme, look.text].includes(name as never) ? '✓ ' : ''}{name}</option>
          ))}
        </select>
        <select
          className="button" aria-label="Help" value=""
          onChange={(e) => window.open(e.target.value, '_blank', 'noopener')}
        >
          <option value="" hidden>Help</option>
          {Object.entries(HELP).map(([name, link]) => <option key={name} value={link}>{name}</option>)}
        </select>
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
                    analysis={tab.analysis!} project={project} initial={tab.submitted} onProject={update}
                    onStarted={(job, submitted) => {
                      setTabs((all) => all.map((t) => (t.id === tab.id ? { ...t, kind: 'job', job, submitted } : t)))
                      setProject((now) => now && { ...now, job })
                      follow(job.id)
                    }}
                  />
                )}
                {tab.kind === 'job' && (
                  <>
                    {tab.job!.status !== 'running' && analysisOf(tab) && (
                      <button
                        className="again"
                        onClick={() => setTabs((all) => all.map((t) => (t.id === tab.id ? { ...t, kind: 'form', analysis: analysisOf(tab) } : t)))}
                      >
                        {tab.submitted ? 'Change settings' : 'Run again…'}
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
          folder={browsing === 'save' && project?.path ? folderOf(project.path) : undefined}
        />
      )}
      {choosing && (
        <OpenOrAdd
          name={fileName(choosing.path)} onClose={() => setChoosing(null)}
          onOpen={() => openInstead(choosing)}
          onAdd={async () => { await addTo((revision) => addProject(choosing.path, revision)); setChoosing(null) }}
        />
      )}
      {managing && ready && (
        <SampleTable project={project} onProject={update} onClose={() => setManaging(false)} />
      )}
      {inspection && (
        <ImportDialog
          found={inspection}
          onClose={() => setInspection(null)}
          onImport={async (choices) => { await addTo((revision) => importCsv({ ...choices, revision })); setInspection(null) }}
        />
      )}
    </div>
  )
}

function OpenOrAdd({ name, onClose, onOpen, onAdd }: {
  name: string; onClose: () => void; onOpen: () => Promise<void>; onAdd: () => Promise<void>
}) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const run = async (action: () => Promise<void>) => {
    setBusy(true)
    setError(null)
    try { await action() } catch (reason) { setError(describeError(reason)) }
    setBusy(false)
  }
  return (
    <Modal title={`Open ${name}`} onClose={onClose}>
      <p>Open it instead of this workspace, or add its samples, regions and drawings to this one?</p>
      {error && <p role="alert">{error}</p>}
      <footer>
        <button disabled={busy} onClick={() => void run(onAdd)}>Add to this one</button>
        <button disabled={busy} className="primary" onClick={() => void run(onOpen)}>Open instead</button>
      </footer>
    </Modal>
  )
}
