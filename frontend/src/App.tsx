import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import {
  addProject, ApiError, cancelJob, describeError, dismissNotes, fetchJob, fetchProject, importCsv, importFlowJo, inspectCsv, listAnalyses,
  openProject, saveProject, type Analysis, type CsvInspection, type FileEntry, type Job, type Project,
} from './api'
import { AnalysisForm, type Submitted } from './AnalysisForm'
import { ask, differences, listed, opened, Outdated, sourceOf, started, workspaceName, type Care, type Source } from './edits'
import { Explorer } from './Explorer'
import type { SpotsDraft } from './ExplorerParts'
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

interface Tab {
  id: number
  kind: 'plot' | 'form' | 'job'
  title: string
  analysis?: Analysis
  job?: Job
  submitted?: Submitted
  /** The workspace that it was made from. A plot always shows the one that is open. */
  source?: Source
  /** Start without the last settings used. */
  fresh?: boolean
  spots?: SpotsDraft | null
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
  const [managing, setManaging] = useState(false)
  const [inspection, setInspection] = useState<CsvInspection | null>(null)
  const [error, setError] = useState<string | null>(null)
  /** What to know about the last change. Notes about files stay with the project instead. */
  const [notes, setNotes] = useState<string[]>([])
  /** The project when a window for opening or saving was opened, or when its changes were last shown there. */
  const looked = useRef<Project | null>(null)
  const browse = (mode: 'open' | 'save') => { looked.current = project; setBrowsing(mode) }
  /** The workspace that the tabs belong to. */
  const [known, setKnown] = useState<{ instance: string; name: string; path: string | null } | null>(null)
  const [replaced, setReplaced] = useState('')
  if (project && (known?.instance !== project.instance || known.path !== project.path)) {
    const next = { instance: project.instance, name: workspaceName(project), path: project.path }
    if (known && known.instance !== next.instance) {
      // Somebody opened it from another window, and nothing here belongs to it.
      setReplaced(`Another workspace, ${next.name}, was opened from another window. Earlier results and settings now say which workspace they are from. `
        + 'Plots have started again, and any outline being drawn was not saved.')
    }
    // Saving for the first time gives the file that everything here belongs to.
    if (known?.instance === next.instance && !known.path)
      setTabs((all) => all.map((t) => (t.source?.instance === next.instance && !t.source.path ? { ...t, source: { ...t.source, path: next.path } } : t)))
    setKnown(next)
  }

  const follow = (id: number) => {
    if (!watched.current.has(id)) setUnfinished((all) => (all.includes(id) ? all : [...all, id]))
  }
  /** Answers can arrive out of order, so never go back to an older one. */
  const hear = (next: Project) => {
    opened(next.instance)
    setProject((now) => (now && next.revision < now.revision ? now : next))
  }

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

  /** Do something to the workspace as it was when somebody chose to. If anything they could see is different now,
   * show how things are, and leave them to choose again. */
  const decide = async (done: string, action: (revision: number, seen: Project) => Promise<Project | null>, care?: Care) => {
    for (;;) {
      const seen = looked.current!
      try {
        return await ask(seen, (revision) => action(revision, seen), care)
      } catch (reason) {
        if (!(reason instanceof Outdated)) throw reason
        hear(reason.project)
        looked.current = reason.project
        const changed = differences(seen, reason.project)
        if (changed.length) throw new Error(`Nothing was ${done}, because ${listed(changed)} since this was shown. Look at it again, then choose again`)
      }
    }
  }
  const addTo = async (action: (revision: number) => Promise<Project>) => update((await decide('added', action))!)

  const openInstead = async (entry: FileEntry) => {
    // People agree to lose only the changes that they can see.
    const next = await decide('opened', async (revision, { unsaved }) =>
      (unsaved && !window.confirm('Your unsaved changes will be lost. Open this workspace anyway?') ? null : openProject(entry.path, unsaved, revision)), { about: 'everything' })
    if (!next) return
    setNotes([])
    setReplaced('')
    update(next)
    setKnown({ instance: next.instance, name: workspaceName(next), path: next.path })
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
    update((await decide('saved', (revision) => saveProject({ folder, name, overwrite, revision })))!)
    setBrowsing(null)
  }
  const dismiss = () => dismissNotes(project!.notes.map((note) => note.id)).then(hear, (reason) => setError(describeError(reason)))

  const change = (id: number, next: Partial<Tab> | ((tab: Tab) => Partial<Tab>)) =>
    setTabs((all) => all.map((t) => (t.id === id ? { ...t, ...(typeof next === 'function' ? next(t) : next) } : t)))
  /** Where a tab is from, if that is not what is open now. Settings can still be used after saving as another file, but
   * a result belongs to the file that it was made from. */
  const earlier = ({ kind, source }: Tab) => (source && project
    && (source.instance !== project.instance || (kind === 'job' && source.path !== project.path)) ? source : undefined)
  const analysisOf = (tab: Tab) => tab.analysis ?? analyses.find((a) => a.title === tab.title)
  /** Where to offer to save it. */
  const file = project?.path ?? project?.suggested
  const ready = project !== null && project.samples.length > 0
  const sections = [...new Set(analyses.map((a) => a.section))].toSorted((a, b) => place(a) - place(b))
  return (
    <div className="app">
      <header className="top">
        <h1>CytoMAP</h1>
        <button onClick={() => browse('open')}>Open…</button>
        <button onClick={() => browse('save')} disabled={!ready}>Save…</button>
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
              add({ id: nextTab++, kind: 'form', title: analysis.title, analysis, source: sourceOf(project) })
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
      {replaced && (
        <p role="alert" className="banner">
          {replaced} <button onClick={() => setReplaced('')} aria-label="Dismiss">✕</button>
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
                {tab.kind === 'plot' && <Explorer key={project.instance} project={project} onProject={update} onError={setError} showing={tab.id === active} spots={tab.spots ?? null} onSpots={(next) => change(tab.id, ({ spots = null }) => ({ spots: next(spots) }))} />}
                {tab.kind === 'form' && (
                  <AnalysisForm
                    analysis={tab.analysis!} project={project} initial={tab.submitted} fresh={tab.fresh} from={earlier(tab) && workspaceName(earlier(tab)!)} onProject={update}
                    onUse={() => change(tab.id, { source: sourceOf(project) })}
                    onRestart={() => {
                      const fresh: Tab = { id: nextTab++, kind: 'form', title: tab.title, analysis: tab.analysis, source: sourceOf(project), fresh: true }
                      setTabs((all) => all.map((t) => (t.id === tab.id ? fresh : t)))
                      setActive(fresh.id)
                    }}
                    onStarted={(job, submitted, edited) => {
                      started(job)
                      // Keep whatever people have typed since.
                      if (edited) add({ id: nextTab++, kind: 'job', title: tab.title, analysis: tab.analysis, job, submitted, source: job.source })
                      else change(tab.id, { kind: 'job', job, submitted, source: job.source })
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
                        onClick={() => change(tab.id, { kind: 'form', analysis: analysisOf(tab) })}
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
            <button className="primary" onClick={() => browse('open')}>Choose files…</button>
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
