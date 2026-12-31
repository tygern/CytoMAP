/** What a plot is given by the rest of the page. */
import { ApiError, fetchProject, type Project } from '../api'
import type { Edit } from '../edits'

export interface Workspace {
  project: Project
  /** Show the workspace as it is now. */
  onProject: (project: Project) => void
  onEdit: Edit
  onError: (message: string | null) => void
  /** Whether this plot's tab is the one on screen. */
  showing: boolean
}

/** Make a change. The first text says what was not done if it is refused. */
export type TryTo = (what: string, ...change: Parameters<Edit>) => void

/** If an analysis has changed something that is not on screen yet, show how things are now. */
export async function caughtUp(reason: unknown, { onProject }: Workspace): Promise<boolean> {
  if (!(reason instanceof ApiError && reason.stale)) return false
  try {
    onProject(await fetchProject())
    return true
  } catch { return false }
}
