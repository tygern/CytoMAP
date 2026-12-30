import { tableFromIPC } from 'apache-arrow'
import type { components } from './schema'

type Schemas = components['schemas']
export type Project = Schemas['ProjectInfo']
export type Sample = Schemas['SampleInfo']
export type FolderListing = Schemas['FolderListing']
export type FileEntry = Schemas['FileEntry']
export type CsvInspection = Schemas['CsvInspectionInfo']
export type CsvImport = Schemas['CsvImportRequest']
export type Point = [number, number]

export class ApiError extends Error {
  readonly status: number
  constructor(message: string, status: number) {
    super(message)
    this.status = status
  }
}

export const describeError = (error: unknown) =>
  error instanceof Error ? error.message : String(error)

async function request(url: string, init?: RequestInit): Promise<Response> {
  let response: Response
  try {
    response = await fetch(url, init)
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') throw error
    throw new Error('CytoMAP has stopped running. Start it again to continue.')
  }
  if (response.ok) return response
  const text = await response.text()
  let message = text
  try {
    const detail: unknown = JSON.parse(text).detail
    if (typeof detail === 'string') message = detail
  } catch {
    // Not JSON: show the text as it is.
  }
  throw new ApiError(message || `Request failed (${response.status})`, response.status)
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

export const fetchProject = async (signal?: AbortSignal): Promise<Project> =>
  (await request('/api/project', { signal })).json()

export const openProject = async (path: string): Promise<Project> =>
  (await post('/api/project/open', { path })).json()

export const saveProject = async (body: Schemas['SaveRequest']): Promise<Project> =>
  (await post('/api/project/save', body)).json()

export const listFolder = async (path?: string, signal?: AbortSignal): Promise<FolderListing> =>
  (await request(`/api/files${path ? `?${new URLSearchParams({ path })}` : ''}`, { signal })).json()

export const inspectCsv = async (path: string): Promise<CsvInspection> =>
  (await post('/api/import/csv/inspect', { path })).json()

export const importCsv = async (body: CsvImport): Promise<Project> =>
  (await post('/api/import/csv', body)).json()

export const importFlowJo = async (path: string): Promise<Project> =>
  (await post('/api/import/flowjo', { path })).json()

export const removeSample = async (id: number): Promise<Project> =>
  (await request(`/api/samples/${id}`, { method: 'DELETE' })).json()

/** Interleaved x, y coordinates, ready to hand to the GPU. */
export async function fetchPositions(
  id: number, x: string, y: string, signal?: AbortSignal,
): Promise<Float32Array> {
  const query = new URLSearchParams({ x, y })
  const response = await request(`/api/samples/${id}/points?${query}`, { signal })
  const [xs, ys] = (await arrowColumn(response, 'x', 'y')) as Float32Array[]
  const positions = new Float32Array(xs.length * 2)
  for (let i = 0; i < xs.length; i++) {
    positions[2 * i] = xs[i]
    positions[2 * i + 1] = ys[i]
  }
  return positions
}

/** One byte per cell: 1 if it is inside the gate. */
export async function previewGate(
  id: number, x: string, y: string, vertices: Point[],
): Promise<Uint8Array> {
  const [members] = await arrowColumn(
    await post(`/api/samples/${id}/gate-preview`, { x, y, vertices }), 'member',
  )
  return members as Uint8Array
}

export async function fetchGateMembers(id: number, index: number): Promise<Uint8Array> {
  const [members] = await arrowColumn(
    await request(`/api/samples/${id}/gates/${index}/members`), 'member',
  )
  return members as Uint8Array
}
