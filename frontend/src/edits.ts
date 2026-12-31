/** Make changes to the workspace one at a time, and only to what was on screen. */
import { ApiError, fetchProject, type Job, type Model, type Project, type Sample } from './api'

/** How things were at one time, only as far as is needed to notice changes. */
interface State { instance: string; revision: number; holds: Map<string, string | number> }
/** What the last of our own changes led to, by the version that each was made to. */
const ours = new Map<number, State>()
const KEPT = 100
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

const fingerprint = (text: string) => {
  let hash = 0
  for (let i = 0; i < text.length; i++) hash = (Math.imul(hash, 31) + text.charCodeAt(i)) | 0
  return `${text.length} ${hash}`
}
/** Names and groups of samples, and names and colours of regions, are left out. */
const stateOf = ({ instance, revision, samples, models, drawings }: Project): State => ({
  instance, revision, holds: new Map<string, string | number>([
    ...samples.map((s) => [`sample ${s.id}`, s.contents] as const), ...models.map((m) => [`model ${m.name}`, `${m.version} ${m.outdated}`] as const),
    ...Object.entries(drawings).map(([name, drawing]) => [`drawing ${name}`, fingerprint(JSON.stringify(drawing))] as const),
  ]),
})

/** Whether some things are still the same. */
function untouched(before: State, now: State, about: Chosen | 'everything') {
  const all = about === 'everything' ? [...before.holds.keys(), ...now.holds.keys()] : [
    ...(about.samples ?? []).map((id) => `sample ${id}`), ...(about.models ?? []).map((name) => `model ${name}`),
    ...(about.drawings ?? []).map((name) => `drawing ${name}`),
  ]
  return before.instance === now.instance && all.every((name) => before.holds.get(name) === now.holds.get(name))
}

let open = ''
/** Forget what was done to any other workspace. */
export const opened = (instance: string) => {
  if (instance === open) return
  open = instance
  ours.clear()
  own.clear()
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
  const work = async () => {
    let at = stateOf(seen)
    for (;;) {
      for (let next = ours.get(at.revision); next && after !== 'never' && (after === 'edits' || untouched(at, next, about)); next = ours.get(at.revision)) at = next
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
        if (after === 'never' || reached === at.revision || reached !== now.revision || !untouched(at, stateOf(now), about)) throw new Outdated(reason.message, now)
        at = stateOf(now)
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
    if (next.revision === revision + 1) ours.set(revision, stateOf(next))
    if (ours.size > KEPT) ours.delete(ours.keys().next().value!)
    return next
  }, care)

/** The workspace that something was made from or for, as it was then. */
export type Source = Job['source']
export const sourceOf = ({ instance, path, unsaved }: Project): Source => ({ instance, path, unsaved })
export const workspaceName = ({ path, suggested }: { path: string | null; suggested?: string | null }) => (path ?? suggested)?.split(/[\\/]/).at(-1)!.replace(/\.cytomap$/, '') ?? 'New workspace'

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
  if (!found.length && old.version !== next.version) return [`the region numbers of ${name} mean other cells`]
  return found.length || same(old, next) ? found : [`the settings or colours of ${name} changed`]
}

/** How the things that somebody chose are different now, in words. Changes to anything else are left out. Without
 * a choice, it is about everything. */
export function differences(
  before: Project, now: Project, chosen?: Chosen,
): string[] {
  if (before.instance !== now.instance) return [`another workspace, ${workspaceName(now)}, was opened`]
  const both = [before, now]
  const { samples = [], models = [], drawings = [] } = chosen ?? {
    samples: both.flatMap((p) => p.samples.map((s) => s.id)), models: both.flatMap((p) => p.models.map((m) => m.name)),
    drawings: both.flatMap((p) => Object.keys(p.drawings)),
  }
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
