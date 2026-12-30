/** Make changes to the workspace one at a time, and only to what was on screen. */
import { ApiError, fetchProject, type Project } from './api'

/** The version that each of our own changes led to, from the version that it was made to. */
const ours = new Map<number, number>()
let last: Promise<unknown> = Promise.resolve()

/** Something had changed that this page had not heard about, so nothing was done. Here is how things are now. */
export class Outdated extends Error {
  readonly project: Project
  constructor(message: string, project: Project) {
    super(message)
    this.project = project
  }
}

/** Ask for something that depends on what was on screen at version `seen`. The server refuses if anybody else has
 * changed something since. Requests made quickly in a row wait for each other, and our own earlier changes do not
 * count, unless `strict`. */
export function ask<T>(seen: number, action: (revision: number) => Promise<T>, strict = false): Promise<T> {
  const work = async () => {
    let revision = seen
    while (!strict && ours.has(revision)) revision = ours.get(revision)!
    try {
      return await action(revision)
    } catch (reason) {
      if (!(reason instanceof ApiError && reason.stale)) throw reason
      throw new Outdated(reason.message, await fetchProject())
    }
  }
  const done = last.then(work)
  last = done.catch(() => undefined)
  return done
}

/** Change part of the workspace. To open another, use `ask`, or whatever is waiting would be done to that one. */
export const edit = (seen: number, action: (revision: number) => Promise<Project>, strict = false) =>
  ask(seen, async (revision) => {
    const next = await action(revision)
    // Any further on, and something else has changed too.
    if (next.revision === revision + 1) ours.set(revision, next.revision)
    return next
  }, strict)

/** How the things that somebody chose are different now, in words. Changes to anything else are left out. */
export function differences(
  before: Project, now: Project, chosen: { samples: number[]; models?: string[]; drawings?: string[] },
): string[] {
  const about = (name: string, old: unknown, next: unknown) =>
    (old === undefined || JSON.stringify(old) === JSON.stringify(next) ? [] : [`${name} ${next === undefined ? 'was removed' : 'changed'}`])
  return [
    ...chosen.samples.flatMap((id) => {
      const [old, next] = [before, now].map((project) => project.samples.find((s) => s.id === id))
      if (!old || !next) return old ? [`${old.name} was removed`] : []
      if (old.contents !== next.contents) return [`the cells, cell types or regions of ${old.name} changed`]
      return about(`the name, group or value of ${old.name}`,
        [old.name, old.group, old.annotation, old.microns], [next.name, next.group, next.annotation, next.microns])
    }),
    ...(chosen.models ?? []).flatMap((name) => {
      const [old, next] = [before, now].map((project) => project.models.find((m) => m.name === name))
      return about(name, old, next)
    }),
    ...(chosen.drawings ?? []).flatMap((name) => about(name, before.drawings[name], now.drawings[name])),
  ]
}
