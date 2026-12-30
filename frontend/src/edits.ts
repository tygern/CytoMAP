/** Make changes to the workspace one at a time, and only to what was on screen. */
import { ApiError, fetchProject, type Job, type Model, type Project, type Sample } from './api'

/** What each of our own changes led to, by the version that it was made to. */
const ours = new Map<number, Project>()
/** Analyses that this page started. */
const own = new Set<number>()
let last: Promise<unknown> = Promise.resolve()

/** Something had changed that this page had not heard about, so nothing was done. Here is how things are now. */
export class Outdated extends Error {
  readonly project: Project
  constructor(message: string, project: Project) {
    super(message)
    this.project = project
  }
}

export const started = (job: Job) => { own.add(job.id) }

/** Things in the workspace, by id or name. */
export interface Chosen { samples?: number[]; models?: string[]; drawings?: string[] }
const everything = (...projects: Project[]): Chosen => ({
  samples: projects.flatMap((p) => p.samples.map((s) => s.id)),
  models: projects.flatMap((p) => p.models.map((m) => m.name)),
  drawings: projects.flatMap((p) => Object.keys(p.drawings)),
})

/** Whether some things still hold the same. Names and groups of samples are left out. */
function untouched(before: Project, now: Project, { samples = [], models = [], drawings = [] }: Chosen) {
  const holds = (project: Project) => [
    samples.map((id) => project.samples.find((s) => s.id === id)?.contents ?? null),
    models.map((name) => project.models.find((m) => m.name === name) ?? null), drawings.map((name) => project.drawings[name] ?? null),
  ]
  return before.instance === now.instance && same(holds(before), holds(now))
}

/** How to deal with changes that are not on screen yet. The server refuses if anybody else has made one. */
export interface Care {
  /** What the request would replace, remove or rely on. If an analysis of our own has just changed it, nobody has seen
   * that yet, so nothing is done. */
  about?: Chosen | 'everything'
  /** `edits`: go on after our own edits, since people know what they have just done. `untouched`: only if those left
   * what it is about alone. `never`: only what was on screen will do. */
  after?: 'edits' | 'untouched' | 'never'
}

/** Ask for something that depends on what was on screen, as in `seen`. Requests made quickly in a row wait for each
 * other. */
export function ask<T>(seen: Project, action: (revision: number) => Promise<T>, { about = {}, after = 'edits' }: Care = {}): Promise<T> {
  const fits = (before: Project, now: Project) => untouched(before, now, about === 'everything' ? everything(before, now) : about)
  const work = async () => {
    let at = seen
    for (;;) {
      for (let next = ours.get(at.revision); next && after !== 'never' && (after === 'edits' || fits(at, next)); next = ours.get(at.revision)) at = next
      try {
        return await action(at.revision)
      } catch (reason) {
        if (!(reason instanceof ApiError && reason.stale)) throw reason
        const now = await fetchProject()
        // See whether our own analyses and edits explain everything that has changed.
        const runs = new Map(Object.entries(now.runs).filter(([id]) => own.has(Number(id))).map(([, step]) => step))
        let [reached, next] = [at.revision, at.revision]
        do {
          reached = next
          next = Math.max(runs.get(reached) ?? 0, ours.get(reached)?.revision ?? 0)
        } while (next > reached)
        if (after === 'never' || reached === at.revision || reached !== now.revision || !fits(at, now)) throw new Outdated(reason.message, now)
        at = now
      }
    }
  }
  const done = last.then(work)
  last = done.catch(() => undefined)
  return done
}

/** Change part of the workspace. To open another, use `ask`, or whatever is waiting would be done to that one. */
export const edit = (seen: Project, action: (revision: number) => Promise<Project>, care?: Care) =>
  ask(seen, async (revision) => {
    const next = await action(revision)
    // Any further on, and something else has changed too.
    if (next.revision === revision + 1) ours.set(revision, next)
    return next
  }, care)

/** The workspace that something was made from or for, as it was then. */
export type Source = Job['source']
export const sourceOf = ({ instance, path, unsaved }: Project): Source => ({ instance, path, unsaved })
export const workspaceName = ({ path }: Pick<Source, 'path'>) => path?.split(/[\\/]/).at(-1)!.replace(/\.cytomap$/, '') ?? 'New workspace'

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b)
const written = (value: unknown): string =>
  (value === null || value === undefined || value === '' ? 'nothing' : Array.isArray(value) ? value.join(', ') || 'nothing' : String(value))
const altered = (what: string, old: unknown, next: unknown) =>
  (same(old, next) ? [] : [`${what} changed from ${written(old)} to ${written(next)}`])

/** What was added to, removed from or changed in some named things. */
function among<T>(old: [string, T][], next: [string, T][], where: string, change: (name: string, old: T, next: T) => string[]): string[] {
  const [before, now] = [new Map(old), new Map(next)]
  return [
    ...old.flatMap(([name, value]) => (now.has(name) ? change(name, value, now.get(name)!) : [`${name} was removed${where && ` from ${where}`}`])),
    ...next.filter(([name]) => !before.has(name)).map(([name]) => `${name} was added${where && ` to ${where}`}`),
  ]
}

function betweenSamples(old: Sample, next: Sample): string[] {
  const { name } = next
  const scan = (s: Sample, data: 'raster' | 'cell') => s[data] && `radius ${s[data].radius}`
  const contents = [
    ...altered(`the number of cells in ${name}`, old.n_cells, next.n_cells),
    ...among(old.gates.map((g) => [g.path.join('/'), g.count]), next.gates.map((g) => [g.path.join('/'), g.count]), name,
      (gate, a, b) => altered(`the number of ${gate} cells in ${name}`, a, b)),
    ...among(old.channels.map((c) => [c, 0]), next.channels.map((c) => [c, 0]), name, () => []),
    ...among(old.labels.map((l) => [l, 0]), next.labels.map((l) => [l, 0]), name, () => []),
    ...altered(`the raster neighbourhoods of ${name}`, scan(old, 'raster'), scan(next, 'raster')),
    ...altered(`the cell centred neighbourhoods of ${name}`, scan(old, 'cell'), scan(next, 'cell')),
  ]
  return [
    ...(old.name === name ? [] : [`${old.name} is now called ${name}`]),
    ...altered(`the group of ${name}`, old.group, next.group),
    ...altered(`the value of ${name}`, old.annotation, next.annotation),
    ...altered(`µm per unit of ${name}`, old.microns, next.microns),
    ...contents,
    ...among(old.surfaces.map((s) => [s.name, s]), next.surfaces.map((s) => [s.name, s]), name,
      (surface, a, b) => (same(a, b) ? [] : [`${surface} in ${name} changed`])),
    // Some changes only show in the values themselves, such as cells that moved.
    ...(old.contents !== next.contents && !contents.length ? [`the cells, regions or surfaces of ${name} changed`] : []),
  ]
}

function betweenModels(name: string, old: Model, next: Model): string[] {
  const found = [
    ...altered(`the regions of ${name}`, old.names, next.names),
    ...(old.outdated === next.outdated ? [] : [next.outdated ? `${name} is now out of date: ${next.outdated}` : `${name} is no longer out of date`]),
  ]
  if (!found.length && old.version !== next.version) return [`${name} was found again`]
  return found.length || same(old, next) ? found : [`the settings or colours of ${name} changed`]
}

/** How the things that somebody chose are different now, in words. Changes to anything else are left out. Without
 * a choice, it is about everything. */
export function differences(
  before: Project, now: Project, chosen?: Chosen,
): string[] {
  if (before.instance !== now.instance) return [`another workspace, ${workspaceName(now)}, was opened`]
  const { samples = [], models = [], drawings = [] } = chosen ?? everything(before, now)
  const found = [
    ...before.samples.filter((s) => samples.includes(s.id)).flatMap((old) => {
      const next = now.samples.find((s) => s.id === old.id)
      return next ? betweenSamples(old, next) : [`${old.name} was removed`]
    }),
    ...now.samples.filter((s) => samples.includes(s.id) && !before.samples.some((o) => o.id === s.id)).map((s) => `${s.name} was added`),
    ...among(before.models.filter((m) => models.includes(m.name)).map((m) => [m.name, m]),
      now.models.filter((m) => models.includes(m.name)).map((m) => [m.name, m]), '', betweenModels),
    ...among(Object.entries(before.drawings).filter(([name]) => drawings.includes(name)),
      Object.entries(now.drawings).filter(([name]) => drawings.includes(name)), '', (name, a, b) => (same(a, b) ? [] : [`${name} changed`])),
  ]
  const order = (project: Project) => project.samples.map((s) => s.id)
  if (!chosen && !found.length && !same(order(before), order(now))) found.push('the order of the samples changed')
  return found
}

/** Many changes, shortened to be read. */
export const listed = (changes: string[]) =>
  [...changes.slice(0, 5), ...(changes.length > 5 ? [`${changes.length - 5} more things changed`] : [])].join(', and ')
