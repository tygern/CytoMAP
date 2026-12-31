import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import { flushSync } from 'react-dom'
import {
  addProject, ApiError, cancelJob, describeError, dismissNotes, fetchJob, fetchProject, importCsv, importFlowJo, inspectCsv, listAnalyses,
  openProject, saveProject, type Analysis, type CsvInspection, type FileEntry, type Job, type Project,
} from './api'
import { AnalysisForm, type Submitted } from './AnalysisForm'
import { ask, change, workspaceName, type Edit, type Source } from './edits'
import { Explorer } from './Explorer'
import { FileBrowser } from './FileBrowser'
import { ImportDialog } from './ImportDialog'
import { changeLook, TEXT_SIZES, THEMES, useLook, type Look } from './look'
import { Modal } from './Modal'
import { OtherWindow, useTakenOver } from './OtherWindow'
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

interface Tab {
  id: number
  kind: 'plot' | 'form' | 'job'
  title: string
  analysis?: Analysis
  job?: Job
  submitted?: Submitted
  /** The file that a result was made from. Anything else shows or uses what is open. */
  source?: Source
}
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
  const takenOver = useTakenOver()
  const [managing, setManaging] = useState(false)
  const [inspection, setInspection] = useState<CsvInspection | null>(null)
  const [error, setError] = useState<string | null>(null)
  /** What to know about the last change. Notes about files stay with the project instead. */
  const [notes, setNotes] = useState<string[]>([])
  const follow = (id: number) => {
    if (!watched.current.has(id)) setUnfinished((all) => (all.includes(id) ? all : [...all, id]))
  }
  /** Answers can arrive out of order, so never go back to an older one. */
  const hear = (next: Project) =>
    // Show it at once, so that whatever is done next starts from it.
    flushSync(() => setProject((now) => (now && next.revision < now.revision ? now : next)))

  /** Opening or changing the workspace may bring notes, which stay until they are dismissed. */
  const update = (next: Project) => {
    hear(next)
    if (next.job) follow(next.job.id)
    const news = next.warnings.filter((note) => !next.notes.some(({ text }) => text === note))
    if (news.length) setNotes(news)
  }

  useEffect(() => {
    const abort = new AbortController()
    const failed = (reason: unknown) => { if (!abort.signal.aborted) setError(describeError(reason)) }
    fetchProject(abort.signal).then((found) => {
      update(found)
      // The page may have been closed or loaded again while an analysis was running.
      const { job } = found
      if (!job) return
      const tab: Tab = { id: nextTab++, kind: 'job', title: job.title, job, source: job.source }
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
    if (takenOver || (!project?.unsaved && !unfinished.length)) return
    const warn = (event: BeforeUnloadEvent) => event.preventDefault()
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [takenOver, project?.unsaved, unfinished.length])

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

  const edit: Edit = (action, { seen = project!, harmless } = {}) => change(seen, action, update, harmless)

  const openInstead = async (entry: FileEntry) => {
    const { unsaved } = project!
    if (unsaved && !window.confirm('Your unsaved changes will be lost. Open this workspace anyway?')) return
    const next = await ask(project!, (revision) => openProject(entry.path, unsaved, revision), hear)
    const plot = newPlot()
    flushSync(() => {
      setNotes([])
      setTabs([plot])
      setActive(plot.id)
      update(next)
    })
    setChoosing(null)
  }

  const open = async (entry: FileEntry) => {
    if (entry.kind === 'workspace') {
      if (project?.samples.length) setChoosing(entry)
      else await openInstead(entry)
    } else if (entry.kind === 'flowjo') {
      await edit((revision) => importFlowJo(entry.path, revision))
    } else {
      setInspection(await inspectCsv(entry.path))
    }
    setBrowsing(null)
  }

  const save = async (folder: string, name: string, overwrite: boolean) => {
    await edit(async (revision) => {
      const next = await saveProject({ folder, name, overwrite, revision })
      // Saving for the first time gives the file that everything here belongs to.
      if (!project!.path) setTabs((all) => all.map((t) => (t.source ? { ...t, source: { ...t.source, path: next.path } } : t)))
      return next
    }, { harmless: true })
    setBrowsing(null)
  }
  const dismiss = () => dismissNotes(project!.notes.map((note) => note.id)).then(hear, (reason) => setError(describeError(reason)))

  const alter = (id: number, next: Partial<Tab>) => setTabs((all) => all.map((t) => (t.id === id ? { ...t, ...next } : t)))
  /** The file that a result was made from, if that is not the one that is open now. */
  const earlier = ({ source }: Tab) => (source && source.path !== project?.path ? source : undefined)
  const analysisOf = (tab: Tab) => tab.analysis ?? analyses.find((a) => a.title === tab.title)
  /** Where to offer to save it. */
  const file = project?.path ?? project?.suggested
  const ready = project !== null && project.samples.length > 0
  const sections = [...new Set(analyses.map((a) => a.section))].toSorted((a, b) => place(a) - place(b))
  return (
    <div className="app">
      {takenOver && <OtherWindow />}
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
            {workspaceName(project)}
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
      {project && <Notes about="your data" notes={project.notes.map((note) => note.text)} onDismiss={() => void dismiss()} />}
      <Notes about="your last change" notes={notes} onDismiss={() => setNotes([])} />
      {ready ? (
        <>
          <nav className="tabs" role="tablist">
            {tabs.map((tab) => (
              <div key={tab.id} className={tab.id === active ? 'tab active' : 'tab'}>
                <button role="tab" aria-selected={tab.id === active} onClick={() => setActive(tab.id)}>
                  {tab.title}{earlier(tab) && ` (earlier workspace: ${workspaceName(earlier(tab)!)})`}{tab.job?.status === 'running' && ' …'}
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
                {tab.kind === 'plot' && <Explorer project={project} onProject={hear} onEdit={edit} onError={setError} showing={tab.id === active} />}
                {tab.kind === 'form' && (
                  <AnalysisForm
                    analysis={tab.analysis!} project={project} initial={tab.submitted} onProject={hear}
                    onStarted={(job, submitted, edited) => {
                      const result = { kind: 'job', job, submitted, source: job.source } as const
                      // Keep whatever people have typed since.
                      if (edited) add({ id: nextTab++, title: tab.title, analysis: tab.analysis, ...result })
                      else alter(tab.id, result)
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
                        onClick={() => alter(tab.id, { kind: 'form', analysis: analysisOf(tab), source: undefined })}
                      >
                        {tab.submitted ? 'Change settings' : 'Run again…'}
                      </button>
                    )}
                    <Suspense fallback={<p className="loading">Loading…</p>}><JobView job={tab.job!} from={earlier(tab)} /></Suspense>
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
          initialName={file ? fileName(file) : ''}
          folder={browsing === 'save' && file ? folderOf(file) : undefined}
        />
      )}
      {choosing && (
        <OpenOrAdd
          name={fileName(choosing.path)} onClose={() => setChoosing(null)}
          onOpen={() => openInstead(choosing)}
          onAdd={async () => { await edit((revision) => addProject(choosing.path, revision)); setChoosing(null) }}
        />
      )}
      {managing && ready && (
        <SampleTable project={project} onEdit={edit} onClose={() => setManaging(false)} />
      )}
      {inspection && (
        <ImportDialog
          found={inspection}
          onClose={() => setInspection(null)}
          onImport={async (choices) => { await edit((revision) => importCsv({ ...choices, revision })); setInspection(null) }}
        />
      )}
    </div>
  )
}

function Notes({ about, notes, onDismiss }: { about: string; notes: string[]; onDismiss: () => void }) {
  return notes.length > 0 && (
    <details className="banner warnings">
      <summary>
        {notes.length === 1 ? '1 note' : `${notes.length} notes`} about {about}
        <button aria-label={`Dismiss notes about ${about}`} onClick={(e) => { e.preventDefault(); onDismiss() }}>✕</button>
      </summary>
      <ul>{notes.map((note, i) => <li key={i}>{note}</li>)}</ul>
    </details>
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
