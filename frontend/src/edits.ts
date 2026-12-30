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

/** Change what was on screen at version `seen`. The server refuses if anybody else has changed something since.
 * Changes made quickly in a row wait for each other, and our own earlier ones do not count, unless `strict`. */
export function edit(seen: number, action: (revision: number) => Promise<Project>, strict = false): Promise<Project> {
  const work = async () => {
    let revision = seen
    while (!strict && ours.has(revision)) revision = ours.get(revision)!
    try {
      const next = await action(revision)
      // Any further on, and something else has changed too.
      if (next.revision === revision + 1) ours.set(revision, next.revision)
      return next
    } catch (reason) {
      if (!(reason instanceof ApiError && reason.stale)) throw reason
      throw new Outdated(reason.message, await fetchProject())
    }
  }
  const done = last.then(work)
  last = done.catch(() => undefined)
  return done
}
