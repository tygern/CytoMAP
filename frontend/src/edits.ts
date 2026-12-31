/** Make changes to the workspace one at a time, and only to what was on screen. */
import { ApiError, fetchProject, type Job, type Project } from './api'

/** What each change made here led to, by the revision that it was made to. */
const led = new Map<number, number>()
let last: Promise<unknown> = Promise.resolve()

/** Ask for something that depends on what was on screen, as in `seen`. Requests wait for each other, and go on from
 * what the ones before them changed. The server refuses if an analysis has changed something that is not on screen
 * yet. Then `show` is given how things are now, and people choose again. Something `harmless` is asked for again. */
export function ask<T>(seen: Project, action: (revision: number) => Promise<T>, show: (now: Project) => void, harmless = false): Promise<T> {
  const work = async () => {
    let { revision } = seen
    for (;;) {
      while (led.has(revision)) revision = led.get(revision)!
      try {
        return await action(revision)
      } catch (reason) {
        if (!(reason instanceof ApiError && reason.stale)) throw reason
        const now = await fetchProject()
        show(now)
        if (!harmless || now.instance !== seen.instance) throw reason
        revision = now.revision
      }
    }
  }
  const done = last.then(work)
  last = done.catch(() => undefined)
  return done
}

/** Change part of the workspace, and show the result. To open another, use `ask`, or whatever is waiting would be
 * done to that one. */
export async function change(seen: Project, action: (revision: number) => Promise<Project>, show: (now: Project) => void, harmless?: boolean) {
  show(await ask(seen, async (revision) => {
    const next = await action(revision)
    // Any further on, and an analysis has changed something too.
    if (next.revision === revision + 1) led.set(revision, next.revision)
    return next
  }, show, harmless))
}

/** Changes the workspace on screen. */
export type Edit = (action: (revision: number) => Promise<Project>, how?: { harmless?: boolean; seen?: Project }) => Promise<void>

/** Give something another name. If that puts regions out of date, the server says so, and people have to agree. */
export const renaming = (action: (revision: number, agreed: boolean) => Promise<Project>) => async (revision: number) => {
  try {
    return await action(revision, false)
  } catch (reason) {
    if (!(reason instanceof ApiError && reason.canReplace) || !window.confirm(`${reason.message}. Rename it anyway?`)) throw reason
    return action(revision, true)
  }
}

/** Wait until everything asked for has been answered, and is on screen. */
export async function settled() {
  for (let waited: typeof last | undefined; waited !== last;) {
    waited = last
    await waited
    await new Promise((next) => { setTimeout(next) })
  }
}

/** The file that something was made from, as it was then. */
export type Source = Job['source']
export const workspaceName = ({ path, suggested }: { path: string | null; suggested?: string | null }) => (path ?? suggested)?.split(/[\\/]/).at(-1)!.replace(/\.cytomap$/, '') ?? 'New workspace'
