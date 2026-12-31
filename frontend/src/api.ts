import { tableFromIPC } from 'apache-arrow'
import type { components } from './schema'

type Schemas = components['schemas']
export type Project = Schemas['ProjectInfo']
export type Sample = Schemas['SampleInfo']
export type FolderListing = Schemas['FolderListing']
export type FileEntry = Schemas['FileEntry']
export type CsvInspection = Schemas['CsvInspectionInfo']
export type CsvImport = Schemas['CsvImportRequest']
export type Gate = Schemas['GateInfo']
export type Model = Schemas['ModelInfo']
export type Drawing = Schemas['DrawingInfo']
export type NewGate = Schemas['NewGate']
export type Analysis = Schemas['AnalysisInfo']
export type Job = Schemas['JobInfo']
export type Result = Schemas['ResultInfo']
export type ImageDetails = Schemas['ImageInfo']
export type DataType = Schemas['PointsRequest']['data'] & string
export type SampleChange = Omit<Schemas['SampleChange'], 'revision'>
export type Column = Schemas['ColumnRef']
export type Point = [number, number]

export class ApiError extends Error {
  readonly status: number
  /** Whether asking again to replace what is in the way would work. */
  readonly canReplace: boolean
  /** Whether it was refused because an analysis had changed something since it was shown. */
  readonly stale: boolean
  constructor(message: string, status: number, canReplace = false, stale = false) {
    super(message)
    this.status = status
    this.canReplace = canReplace
    this.stale = stale
  }
}

export const describeError = (error: unknown) =>
  error instanceof Error ? error.message : String(error)

/** Turn a rejected value, such as body.samples.0.group, into words. */
function explain(problem: { loc?: (string | number)[]; msg?: string }): string {
  const name = (problem.loc ?? []).filter((part) => typeof part === 'string' && part !== 'body').at(-1)
  const words = (problem.msg ?? 'Not a usable value').replace(/^Input should be/, 'should be').replace(/^Value error, /, '')
  return name ? `${String(name).replaceAll('_', ' ')}: ${words}` : words
}

/** Says which window a request is from. The server refuses all but the last to be opened. */
const WINDOW = crypto.randomUUID()
/** Happens once another window has taken over. */
export const TAKEN_OVER = 'cytomap:taken-over'

async function request(url: string, init?: RequestInit): Promise<Response> {
  let response: Response
  try {
    response = await fetch(url, { ...init, headers: { ...init?.headers, 'X-CytoMAP-Window': WINDOW } })
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') throw error
    throw new Error('CytoMAP has stopped running. Start it again to continue.')
  }
  if (response.ok) return response
  if (response.status === 423) {
    window.dispatchEvent(new Event(TAKEN_OVER))
    // Nothing here goes on, so what was being done stays as it was behind the cover.
    return new Promise(() => {})
  }
  const text = await response.text()
  let message = text
  let [canReplace, stale] = [false, false]
  try {
    const answer = JSON.parse(text)
    const detail: unknown = answer.detail
    canReplace = answer.can_replace === true
    stale = answer.stale === true
    if (typeof detail === 'string') message = detail
    else if (Array.isArray(detail)) message = detail.map(explain).join('; ')
  } catch {
    // Not JSON: show the text as it is.
  }
  throw new ApiError(message || `Request failed (${response.status})`, response.status, canReplace, stale)
}

const post = (url: string, body: unknown) =>
  request(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })

async function arrowColumn(response: Response, ...names: string[]) {
  const table = tableFromIPC(new Uint8Array(await response.arrayBuffer()))
  return names.map((name) => table.getChild(name)!.toArray())
}

export const askWindow = () => request('/api/window')

export const fetchProject = async (signal?: AbortSignal): Promise<Project> =>
  (await request('/api/project', { signal })).json()

export const openProject = async (path: string, discard: boolean, revision: number): Promise<Project> =>
  (await post('/api/project/open', { path, discard, revision })).json()

export const addProject = async (path: string, revision: number): Promise<Project> =>
  (await post('/api/project/add', { path, revision })).json()

export const saveProject = async (body: Schemas['SaveRequest']): Promise<Project> =>
  (await post('/api/project/save', body)).json()

/** Stop showing notes that somebody has seen. */
export const dismissNotes = async (ids: string[]): Promise<Project> =>
  (await post('/api/project/notes/dismiss', { ids })).json()

export const listFolder = async (path?: string, signal?: AbortSignal): Promise<FolderListing> =>
  (await request(`/api/files${path ? `?${new URLSearchParams({ path })}` : ''}`, { signal })).json()

export const inspectCsv = async (path: string): Promise<CsvInspection> =>
  (await post('/api/import/csv/inspect', { path })).json()

export const importCsv = async (body: CsvImport): Promise<Project> =>
  (await post('/api/import/csv', body)).json()

export const importFlowJo = async (path: string, revision: number): Promise<Project> =>
  (await post('/api/import/flowjo', { path, revision })).json()

export const removeSample = (id: number, revision: number) =>
  project(send('DELETE', `/api/samples/${id}?revision=${revision}`))

const encode = encodeURIComponent
const project = async (response: Promise<Response>): Promise<Project> => (await response).json()
const send = (method: string, url: string, body?: unknown) =>
  request(url, {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  })

export const editSample = (id: number, change: Schemas['SampleChange']) =>
  project(send('PATCH', `/api/samples/${id}`, change))
export const orderSamples = (ids: number[], revision: number) =>
  project(post(`/api/samples/order?revision=${revision}`, ids))
export const removeSurface = (id: number, name: string, revision: number) =>
  project(send('DELETE', `/api/samples/${id}/surfaces/${encode(name)}?revision=${revision}`))
export const editSurface = (id: number, name: string, change: Schemas['SurfaceChange']) =>
  project(send('PATCH', `/api/samples/${id}/surfaces/${encode(name)}`, change))
/** With the revision it was drawn on, so that the server can refuse if things have moved on. */
export const saveGate = (gate: NewGate) => project(post('/api/gates', gate))
export const renameGate = (body: Schemas['RenameGate']) => project(post('/api/gates/rename', body))
export const removeGate = (samples: number[], path: string[], revision: number) =>
  project(post('/api/gates/remove', { samples, path, revision }))
export const editChannel = (body: Schemas['ChannelRequest']) =>
  project(post('/api/channels', body))
export const removeModel = (name: string, revision: number) =>
  project(send('DELETE', `/api/models/${encode(name)}?revision=${revision}`))
export const importModels = (path: string, revision: number) =>
  project(post('/api/models/import', { path, revision }))
export const saveDrawing = (name: string, drawing: Schemas['DrawingChange']) =>
  project(send('PUT', `/api/drawings/${encode(name)}`, drawing))
export const removeDrawing = (name: string, revision: number) =>
  project(send('DELETE', `/api/drawings/${encode(name)}?revision=${revision}`))

export const listAnalyses = async (): Promise<Analysis[]> =>
  (await request('/api/analyses')).json()
export const runAnalysis = async (id: string, options: Record<string, unknown>, revision: number): Promise<Job> =>
  (await post(`/api/analyses/${encode(id)}/run`, { options, revision })).json()
export const fetchJob = async (id: number): Promise<Job> => (await request(`/api/jobs/${id}`)).json()
export const cancelJob = (id: number) => send('DELETE', `/api/jobs/${id}`)

/** Which rows of the sample were found, and one array for each requested column. */
export async function fetchPoints(
  id: number, body: Schemas['PointsRequest'], signal?: AbortSignal,
): Promise<{ rows: Uint32Array; columns: Float32Array[] }> {
  const response = await request(`/api/samples/${id}/points`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal,
  })
  const [rows, ...columns] = await arrowColumn(response, 'row', ...body.columns.map((_, i) => `c${i}`))
  return { rows: rows as Uint32Array, columns: columns as Float32Array[] }
}

/** A whole table from a result, and the name to save it under. */
export async function fetchTable(job: number, index: number): Promise<{ url: string; name: string }> {
  const response = await request(`/api/jobs/${job}/tables/${index}`)
  const name = /filename="([^"]+)"/.exec(response.headers.get('Content-Disposition') ?? '')?.[1] ?? 'Table.csv'
  return { url: URL.createObjectURL(await response.blob()), name }
}

export const previewGate = async (
  id: number, gate: Schemas['PolygonGate'],
): Promise<Schemas['GateCount']> => (await post(`/api/samples/${id}/gate-preview`, gate)).json()

export const fetchSurface = async (id: number, name: string, revision: number): Promise<Schemas['SurfaceShape']> =>
  (await request(`/api/samples/${id}/surfaces/${encode(name)}?revision=${revision}`)).json()
export const inspectImage = async (path: string): Promise<ImageDetails> =>
  (await post('/api/image/inspect', { path })).json()
export const fetchImage = async (body: Schemas['ImageRequest']): Promise<string> =>
  URL.createObjectURL(await (await post('/api/image', body)).blob())
