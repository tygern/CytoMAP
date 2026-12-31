import { useLayoutEffect, useRef, useState } from 'react'
import { describeError, runAnalysis, type Analysis, type Job, type Model, type Project } from './api'
import { ask, differences, listed, Outdated } from './edits'
import { FileBrowser } from './FileBrowser'
import { CheckList, chosenSamples, holding, key, meaningOf, mixedNote, NumberInput, NumbersChanged, outdatedNote, sameNumbers, shared, Toggle, type Meaning } from './widgets'

/** The parts of a JSON schema that analyses use, plus hints about which control to show. */
interface Field {
  $ref?: string
  type?: string
  title?: string
  description?: string
  default?: unknown
  enum?: string[]
  widget?: string
  optional?: boolean
  weights?: boolean
  /** Filled in here rather than by people. */
  hidden?: boolean
  groups?: boolean
  placeholder?: string
  when?: Record<string, unknown[]>
}
type Values = Record<string, unknown>
/** What a result was made from, with the names of its samples in case they are removed. */
export interface Submitted { values: Values; samples: { id: number; name: string }[]; seen: Seen }
/** For each option that is a set of regions, what its numbers stood for when people last looked. */
type Seen = Record<string, Meaning>
type CellType = { path: string[]; weight?: number; group?: number | null }
type Channel = { name: string; weight?: number }
type Row = Record<string, string>

const DATA_NAMES: Record<string, string> = {
  cells: 'Individual cells', raster: 'Raster scanned neighbourhoods', cell: 'Cell centred neighbourhoods',
}

function fieldsOf(analysis: Analysis): [string, Field][] {
  const definitions = (analysis.options.$defs ?? {}) as Record<string, Field>
  return Object.entries((analysis.options.properties ?? {}) as Record<string, Field>).map(([name, field]) => {
    const target = field.$ref && definitions[field.$ref.split('/').at(-1)!]
    return [name, { ...target, ...field }]
  })
}

/** Settings are remembered while CytoMAP is open, so that an analysis is easy to repeat. */
const remembered = new Map<string, { values: Values; seen: Seen; instance: string }>()

/** What to send, exactly as it was when somebody chose Run, and how things were then. */
interface Attempt {
  body: Values
  project: Project
  submitted: Submitted
  /** Of what it uses, everything that would make a different result if it changed. */
  uses: { samples: number[]; models: string[]; drawings: string[] }
  /** Samples whose regions would be replaced anyway. */
  making: number[]
  /** The question about replacing regions that people have answered. */
  agreed: string
}

export function AnalysisForm({ analysis, project, initial, fresh, from, onUse, onRestart, onProject, onStarted }: {
  analysis: Analysis
  project: Project
  /** What made a result, to change it. Otherwise, the last settings used are offered. */
  initial?: Submitted
  /** Leave out the last settings used. */
  fresh?: boolean
  /** The workspace that the settings were made for, if another has been opened since. */
  from?: string
  onUse: () => void
  onRestart: () => void
  onProject: (project: Project) => void
  /** `edited` means that people have changed the form since they chose Run. */
  onStarted: (job: Job, submitted: Submitted, edited: boolean) => void
}) {
  const fields = fieldsOf(analysis).filter(([, field]) => !field.hidden)
  const [values, setValues] = useState<Values>(() => {
    const start: Values = Object.fromEntries(fields.map(([name, field]) => [name, field.default]))
    start.samples = project.samples.map((s) => s.id)
    if ('data' in start) {
      const ready = ['raster', 'cell'].find((d) => shared(project.samples, d).ready)
      if (start.data !== 'cells' && start.data !== ready) start.data = ready ?? 'cells'
    }
    // Never swap the samples behind a result for others that nobody chose.
    if (initial) return { ...start, ...initial.values }
    const last = { ...(!fresh && remembered.get(analysis.id)?.values) }
    if (!chosenSamples(project, (last.samples ?? []) as number[]).length) delete last.samples
    // Another workspace has other samples, and nobody has agreed to replace anything there.
    if (remembered.get(analysis.id)?.instance !== project.instance) for (const name of ['samples', 'replace']) delete last[name]
    return { ...start, ...last }
  })
  const meaning = (name: unknown) => meaningOf(`label:${String(name ?? '')}`, project.models)
  /** What the regions were when their numbers were last looked at. */
  const [seen, setSeen] = useState<Seen>(() => {
    const before = initial?.seen ?? (fresh ? undefined : remembered.get(analysis.id)?.seen)
    // Rows that nobody changed start as the regions are now, so there is nothing to compare.
    const untouched = 'groups' in values && values.groups === undefined
    return Object.fromEntries(fields.filter(([, f]) => f.widget === 'model').map(([name]) => {
      const now = meaning(values[name])
      return [name, !untouched && before?.[name]?.column === now.column ? before[name] : now]
    }))
  })
  /** Lists that lost everything in them, where people chose to go on with nothing. */
  const [emptied, setEmptied] = useState<string[]>([])
  const [drafts] = useState(() => new Map<string, string>())
  const [error, setError] = useState<string | null>(null)
  const [starting, setStarting] = useState(false)
  const [browsing, setBrowsing] = useState<string | null>(null)

  const usesSamples = fields.some(([name]) => name === 'samples')
  const samples = usesSamples ? chosenSamples(project, values.samples as number[]) : project.samples
  const model = project.models.find((m) => m.name === values.model)
  const scan = String(values.data ?? model?.data ?? 'cells')
  const available = shared(samples, scan)
  const change = (name: string, value: unknown) => {
    if (name in seen) setSeen((old) => ({ ...old, [name]: meaning(value) }))
    setEmptied((all) => all.filter((n) => n !== name))
    setValues((old) => {
      const next = { ...old, [name]: value }
      if (name === 'model' && 'groups' in old) {
        next.groups = undefined
        if ('name' in old) next.name = value ? `${String(value)} named` : ''
      }
      return next
    })
  }
  /** Some options depend on others, which may themselves be hidden. */
  const applies = (field: Field): boolean => Object.entries(field.when ?? {}).every(([other, allowed]) =>
    allowed.includes(values[other]) && applies(fields.find(([name]) => name === other)?.[1] ?? {}))
  const visible = fields.filter(([, field]) => applies(field))
  // Hidden options keep their usual values, so that a forgotten choice has no effect.
  const chosen: Values = Object.fromEntries(visible.map(([name]) => [name, emptied.includes(name) ? [] : values[name]]))
  if (usesSamples) chosen.samples = samples.map((s) => s.id)
  const sending: Values = Object.fromEntries(visible.map(([name, field]) => [name, clean(field, chosen[name], available, project, model)]))

  // Regions are written as numbers, which mean something else once the regions change.
  const numbered = (name: string) => (name === 'within_model' ? ['within_regions'] : ['groups', 'regions', 'region', 'region_order', 'divide_by'])
    .filter((n) => n in chosen && (n === 'groups' || (chosen[n] ?? '') !== ''))
  const shuffled = visible.map(([name]) => name).filter((name) => {
    const [now, before] = [meaning(chosen[name]), seen[name]]
    // Rows also have the names that the regions will get.
    return before?.column === now.column && now.version !== undefined && numbered(name).length > 0
      && (!sameNumbers(before, now) || (numbered(name).includes('groups') && before.names.join('\n') !== now.names.join('\n')))
  })
  const look = (name: string) => setSeen((old) => ({ ...old, [name]: meaning(chosen[name]) }))
  const startAgain = (name: string) => {
    look(name)
    const defaults = fields.filter(([other]) => numbered(name).includes(other)).map(([other, field]) => [other, field.default])
    setValues((old) => ({ ...old, ...Object.fromEntries(defaults) }))
  }
  // An empty list often means everything, so losing every choice must not turn into that.
  const lost = visible.filter(([name, field]) => field.widget === 'cell_types' && samples.length > 0
    && ((chosen[name] ?? []) as unknown[]).length > 0 && !(sending[name] as unknown[]).length).map(([name]) => name)
  /** What a list says once nothing is left in it. */
  const nothing = (name: string) => (name === 'centres' ? 'Use every cell' : 'Go on without any')

  const outdated = project.models.filter((m) => m.outdated)
  const modelTitles = Object.fromEntries(project.models.map((m) => [m.name, m.outdated ? `${m.name} (out of date)` : m.name]))
  /** Using regions again needs the same measurements that they were found from. */
  const isReuse = analysis.id === 'neighbourhoods.apply_model'

  const removed = usesSamples
    ? initial?.samples.filter(({ id }) => !project.samples.some((s) => s.id === id)).map((s) => s.name) ?? [] : []

  /** The form as it is by the time that an answer arrives. */
  const current = useRef('')
  const form = JSON.stringify([values, emptied, seen])
  useLayoutEffect(() => { current.current = form })
  /** What to ask before replacing regions, if other samples would lose theirs. */
  const questionFor = ({ body, making }: Attempt, now: Project) => {
    // Regions with one name are one set, so making it again takes it away from every other sample.
    const made = MAKES_REGIONS.has(analysis.id) && body.replace ? now.models.find((m) => m.name === String(body.name).trim()) : undefined
    const others = made ? holding(now.samples, made.name).filter((s) => !making.includes(s.id)).map((s) => s.name) : []
    return others.length
      ? `Replace ${made!.name}? It will also be removed from ${others.join(', ')}, which ${others.length === 1 ? 'is' : 'are'} not part of this. `
        + 'To keep it there, cancel and choose another name.' : ''
  }
  /** Start it, or if something else had changed, start exactly the same again. */
  const start = async (attempt: Attempt) => {
    let now = attempt.project
    for (;;) {
      const question = questionFor(attempt, now)
      if (question && question !== attempt.agreed && !window.confirm(question)) return
      attempt.agreed = question
      try {
        const job = await ask(now, (revision) => runAnalysis(analysis.id, attempt.body, revision), { after: 'never' })
        remembered.set(analysis.id, { ...attempt.submitted, instance: now.instance })
        onStarted(job, attempt.submitted, current.current !== form)
        return
      } catch (reason) {
        if (!(reason instanceof Outdated)) {
          setError(describeError(reason))
          return
        }
        now = reason.project
        onProject(now)
        const changed = differences(attempt.project, now, attempt.uses)
        // Without a choice of samples, it uses whatever there is.
        if (!usesSamples && now.instance === attempt.project.instance)
          changed.push(...now.samples.filter((s) => !attempt.uses.samples.includes(s.id)).map((s) => `${s.name} was added`))
        if (changed.length) {
          setError(`Nothing was run, because ${listed(changed)} since this was shown. Check the settings, then run it again`)
          return
        }
        if (current.current !== form) {
          setError('Nothing was run, because you changed the settings while it was starting. Run it again when they are ready')
          return
        }
      }
    }
  }
  const run = async () => {
    setError(null)
    const gone = visible.find(([name]) => lost.includes(name))
    if (gone) {
      setError(`Everything chosen for ${gone[1].title ?? gone[0]} is gone. Choose again, or tick “${nothing(gone[0])}”`)
      return
    }
    // What is not available is not sent, so it does not matter here.
    const wrong = visible.find(([name]) => hasWrongNumber(sending[name]))
    if (wrong) {
      setError(`${wrong[1].title ?? wrong[0]} has something that is not a number. Write numbers like 12.5`)
      return
    }
    if (usesSamples && !samples.length) {
      setError('Choose at least one sample')
      return
    }
    // The server would quietly use its own number instead.
    const blank = visible.find(([name, field]) =>
      (field.type === 'integer' || field.type === 'number') && typeof chosen[name] !== 'number')
    if (blank) {
      setError(`Enter a number for ${blank[1].title ?? blank[0]}. It is usually ${String(blank[1].default)}`)
      return
    }
    const body = Object.fromEntries(Object.entries(sending).filter(([, value]) => value !== undefined))
    if (fieldsOf(analysis).some(([name, field]) => name === 'names' && field.hidden)) body.names = model?.names
    // Remember the choices that were really used, not those that are gone and may come back.
    const used = { ...values, ...Object.fromEntries(visible.filter(([, f]) => CHOICES.has(f.widget ?? '')).map(([name]) => [name, sending[name]])) }
    const named = (widgets: string[]) => visible.filter(([, f]) => widgets.includes(f.widget ?? ''))
      .flatMap(([name]) => (sending[name] ?? []) as string | string[])
    setStarting(true)
    await start({
      body, project, agreed: '',
      submitted: { values: used, samples: samples.map(({ id, name }) => ({ id, name })), seen },
      uses: {
        samples: samples.map((s) => s.id), models: [...named(['model', 'models']), ...(MAKES_REGIONS.has(analysis.id) && body.replace ? [String(body.name).trim()] : [])],
        drawings: named(['drawings']),
      },
      making: (usesSamples ? samples : holding(project.samples, String(chosen.model))).map((s) => s.id),
    })
    setStarting(false)
  }

  const control = (name: string, field: Field) => {
    const value = chosen[name]
    const label = field.title ?? name
    const select = (options: string[], names: Record<string, string> = {}, refused: string[] = []) => (
      <select aria-label={label} value={String(value ?? '')} onChange={(e) => change(name, e.target.value)}>
        {(field.optional || !options.includes(String(value ?? ''))) && (
          <option value="">{field.optional ? 'None' : options.length ? 'Choose…' : 'None available'}</option>
        )}
        {options.map((o) => <option key={o} value={o} disabled={refused.includes(o)}>{names[o] ?? o}</option>)}
      </select>
    )
    switch (field.widget) {
      case 'samples':
        return (
          <CheckList
            label={label} chosen={samples.map((s) => String(s.id))}
            options={project.samples.map((s) => ({ id: String(s.id), label: s.name }))}
            onChange={(ids) => change(name, ids.map(Number))}
          />
        )
      case 'cell_types': {
        const list = (value ?? []) as CellType[]
        return (
          <CheckList
            label={label} chosen={list.map((c) => key(c.path))}
            options={available.gates.map((p) => ({ id: key(p), label: p.at(-1)!, indent: p.length - 1 }))}
            onChange={(ids) => change(name, ids.map((id) =>
              list.find((c) => key(c.path) === id) ?? { path: available.gates.find((p) => key(p) === id)! }))}
            extra={(id) => {
              const set = (next: Partial<CellType>) =>
                change(name, list.map((c) => (key(c.path) === id ? { ...c, ...next } : c)))
              const own = list.find((c) => key(c.path) === id)
              return (
                <>
                  {field.weights && <NumberInput label={`Weight of ${id}`} strict drafts={drafts} value={own?.weight ?? 1} onChange={(w) => set({ weight: w ?? 1 })} />}
                  {field.groups && <NumberInput label={`Group of ${id}`} placeholder="Group" strict drafts={drafts} value={own?.group ?? null} onChange={(g) => set({ group: g })} />}
                </>
              )
            }}
          />
        )
      }
      case 'channels': {
        const list = (value ?? []) as Channel[]
        return (
          <CheckList
            label={label} chosen={list.map((c) => c.name)}
            options={available.channels.map((c) => ({ id: c, label: c }))}
            onChange={(ids) => change(name, ids.map((id) => list.find((c) => c.name === id) ?? { name: id }))}
            extra={(id) => field.weights && (
              <NumberInput
                label={`Weight of ${id}`} strict drafts={drafts} value={list.find((c) => c.name === id)?.weight ?? 1}
                onChange={(w) => change(name, list.map((c) => (c.name === id ? { ...c, weight: w ?? 1 } : c)))}
              />
            )}
          />
        )
      }
      case 'surfaces':
      case 'drawings':
      case 'models': {
        const names = field.widget === 'surfaces' ? available.surfaces
          : field.widget === 'drawings' ? Object.keys(project.drawings) : project.models.map((m) => m.name)
        return (
          <CheckList
            label={label} chosen={((value ?? []) as string[]).filter((v) => names.includes(v))}
            options={names.map((id) => ({ id, label: field.widget === 'models' ? modelTitles[id] : id }))} onChange={(ids) => change(name, ids)}
          />
        )
      }
      case 'model':
        return select(project.models.map((m) => m.name), modelTitles, isReuse ? outdated.map((m) => m.name) : [])
      case 'surface': return select(available.surfaces)
      case 'channel': return select(available.channels)
      case 'cell_type': return select(available.gates.map(key))
      case 'data_type':
        return select(['cells', 'raster', 'cell'].filter((d) => shared(samples, d).ready), DATA_NAMES)
      case 'region_groups': {
        const rows = (value ?? regionRows(model)) as Row[]
        return (
          <Rows
            rows={rows} columns={[['name', 'Name'], ['regions', 'Made from'], ['colour', 'Colour']]}
            onChange={(next) => change(name, next)}
            fresh={{ name: '', regions: '', colour: '#888888' }} canOrder
          />
        )
      }
      case 'value_groups':
        return (
          <Rows
            rows={(value ?? [{ name: '', values: '' }]) as Row[]} columns={[['name', 'Name'], ['values', 'Values']]}
            onChange={(next) => change(name, next)} fresh={{ name: '', values: '' }}
          />
        )
      case 'folder':
      case 'csv_file':
        return (
          <div className="choose">
            <span>{String(value ?? 'Not chosen')}</span>
            <button type="button" onClick={() => setBrowsing(name)}>Choose…</button>
          </div>
        )
      case 'equation':
        return (
          <>
            <textarea aria-label={label} rows={3} value={String(value ?? '')} onChange={(e) => change(name, e.target.value)} />
            <select
              aria-label="Insert a channel or cell type" value=""
              onChange={(e) => change(name, `${String(value ?? '')}[${e.target.value}]`)}
            >
              <option value="">Insert…</option>
              {/* Say which is meant if a name is used twice, or already ends like one of these. */}
              {available.channels.map((c) => {
                const both = available.gates.some((g) => key(g) === c) || / \((channel|cell type|average|total)\)$/.test(c)
                return <option key={`channel:${c}`}>{both ? `${c} (channel)` : c}</option>
              })}
              {available.gates.map((g) => {
                const both = available.channels.includes(key(g)) || / \((channel|cell type|average|total)\)$/.test(key(g))
                return <option key={`gate:${key(g)}`}>{both ? `${key(g)} (cell type)` : key(g)}</option>
              })}
            </select>
          </>
        )
    }
    if (field.enum) return select(field.enum)
    if (field.type === 'integer' || field.type === 'number') {
      return <NumberInput label={label} strict drafts={drafts} value={(value ?? null) as number | null} onChange={(v) => change(name, v)} />
    }
    return (
      <input
        aria-label={label} placeholder={field.placeholder} value={String(value ?? '')}
        onChange={(e) => change(name, e.target.value)}
      />
    )
  }

  const browsed = fields.find(([name]) => name === browsing)
  return (
    <form className="analysis" onSubmit={(e) => { e.preventDefault(); void run() }}>
      <h2>{analysis.title}</h2>
      <p>{analysis.description}</p>
      {from !== undefined && (
        <div role="note" className="notes">
          <p>These settings were made for another workspace, {from}. The samples, cell types and regions here are not the same ones, even if their names are.</p>
          <div className="buttons">
            <button type="button" onClick={() => { if ('replace' in values) change('replace', false); onUse() }}>Use these settings here</button>
            <button type="button" onClick={onRestart}>Start again</button>
          </div>
        </div>
      )}
      {removed.length > 0 && (
        <p role="note" className="notes">
          {removed.join(', ')} {removed.length === 1 ? 'was' : 'were'} used for this result, but {removed.length === 1 ? 'is' : 'are'} no
          longer in the workspace.{!samples.length && ' Choose which samples to use now.'}
        </p>
      )}
      <div className="fields">
        {visible.map(([name, field]) => (
          <div key={name} className={field.widget && LISTS.has(field.widget) ? 'field wide' : 'field'}>
            {field.type === 'boolean' ? (
              <Toggle label={field.title ?? name} checked={Boolean(chosen[name])} onChange={(on) => change(name, on)} />
            ) : (
              <>
                <h3>{field.title ?? name}</h3>
                {control(name, field)}
              </>
            )}
            {(field.widget === 'model' || field.widget === 'models') && outdated
              .filter((m) => isReuse || m.name === chosen[name] || (Array.isArray(chosen[name]) && chosen[name].includes(m.name)))
              .map((m) => <p key={m.name} className="hint">{outdatedNote(m)}</p>)}
            {shuffled.includes(name) && (
              <NumbersChanged
                about="wrote these settings" clear="Start again from the current regions" onClear={() => startAgain(name)} onKeep={() => look(name)}
                before={seen[name]} now={meaning(chosen[name])}
              />
            )}
            {name === (fields.some(([n]) => n === 'data') ? 'data' : 'model') && samples.map((s) => s[scan as 'raster' | 'cell']?.outdated)
              .filter(Boolean).map((note) => <p key={note} role="note" className="notes">{note}</p>)}
            {(lost.includes(name) || emptied.includes(name)) && (
              <Toggle
                label={nothing(name)} checked={emptied.includes(name)}
                onChange={(on) => setEmptied((all) => (on ? [...all, name] : all.filter((n) => n !== name)))}
              />
            )}
            {field.widget === 'channels' && available.mixed.length > 0 && <p className="hint">{mixedNote(available.mixed)}</p>}
            {missingFrom(field, chosen[name], available, project).length > 0 && (
              <p className="hint">No longer available: {missingFrom(field, chosen[name], available, project).join(', ')}</p>
            )}
            {field.description && <p className="hint">{field.description}</p>}
          </div>
        ))}
      </div>
      {error && <p role="alert">{error}</p>}
      <footer><button className="primary" disabled={starting || shuffled.length > 0 || from !== undefined}>{starting ? 'Starting…' : 'Run'}</button></footer>
      {browsed && (
        <FileBrowser
          mode={browsed[1].widget === 'folder' ? 'folder' : 'csv'} onClose={() => setBrowsing(null)}
          onOpen={async (entry) => { change(browsed[0], entry.path); setBrowsing(null) }}
        />
      )}
    </form>
  )
}

/** Analyses that make a set of regions, and can replace one. */
const MAKES_REGIONS = new Set(['neighbourhoods.cluster', 'neighbourhoods.annotate'])

/** Lists of things in the workspace, which may be renamed or removed. */
const CHOICES = new Set(['cell_types', 'channels', 'surfaces', 'drawings', 'models'])
const LISTS = new Set(['samples', 'cell_types', 'channels', 'surfaces', 'drawings', 'models', 'region_groups', 'value_groups'])

const regionRows = (model?: Project['models'][number]): Row[] =>
  model?.names.map((name, i) => ({ name, regions: String(i + 1), colour: model.colours[i] })) ?? []

/** Text that is not a number is kept as NaN, perhaps as a weight inside a list. */
const hasWrongNumber = (value: unknown): boolean =>
  Number.isNaN(value) || (typeof value === 'object' && value !== null && Object.values(value).some(hasWrongNumber))

/** Choices in a list that no longer exist, by name. */
function missingFrom(field: Field, value: unknown, available: ReturnType<typeof shared>, project: Project): string[] {
  const names = (list: unknown) => ((list ?? []) as (string | { name?: string; path?: string[] })[])
    .map((item) => (typeof item === 'string' ? item : item.name ?? key(item.path ?? [])))
  if (!CHOICES.has(field.widget ?? '')) return []
  const left = names(clean(field, value, available, project))
  return names(value).filter((name) => !left.includes(name))
}

/** Leave out choices that no longer exist, such as a cell type that was renamed. */
function clean(field: Field, value: unknown, available: ReturnType<typeof shared>, project: Project, model?: Model): unknown {
  switch (field.widget) {
    case 'region_groups': return value ?? regionRows(model)
    case 'cell_types': return ((value ?? []) as CellType[]).filter((c) => available.gates.some((p) => key(p) === key(c.path)))
    case 'channels': return ((value ?? []) as Channel[]).filter((c) => available.channels.includes(c.name))
    case 'surfaces': return ((value ?? []) as string[]).filter((s) => available.surfaces.includes(s))
    case 'drawings': return ((value ?? []) as string[]).filter((d) => project.drawings[d])
    case 'models': return ((value ?? []) as string[]).filter((m) => project.models.some((x) => x.name === m))
  }
  return value === null ? undefined : value
}

function Rows({ rows, columns, fresh, onChange, canOrder }: {
  rows: Row[]
  columns: [string, string][]
  fresh: Row
  onChange: (rows: Row[]) => void
  canOrder?: boolean
}) {
  return (
    <div className="rows">
      <table>
        <thead><tr>{canOrder && <th>#</th>}{columns.map(([, title]) => <th key={title}>{title}</th>)}<th /></tr></thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>
              {canOrder && <td>{i + 1}</td>}
              {columns.map(([name, title]) => (
                <td key={name}>
                  <input
                    aria-label={`${title} ${i + 1}`} type={name === 'colour' ? 'color' : 'text'} value={row[name]}
                    onChange={(e) => onChange(rows.map((r, j) => (j === i ? { ...r, [name]: e.target.value } : r)))}
                  />
                </td>
              ))}
              <td>
                {canOrder && (
                  <button
                    type="button" aria-label={`Move row ${i + 1} up`} disabled={i === 0}
                    onClick={() => onChange(rows.map((r, j) => (j === i - 1 ? rows[i] : j === i ? rows[i - 1] : r)))}
                  >
                    ↑
                  </button>
                )}
                <button type="button" aria-label={`Remove row ${i + 1}`} onClick={() => onChange(rows.filter((_, j) => j !== i))}>✕</button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <button type="button" onClick={() => onChange([...rows, { ...fresh }])}>Add a row</button>
    </div>
  )
}
