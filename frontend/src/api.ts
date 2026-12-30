import { tableFromIPC } from 'apache-arrow'

export interface Sample {
  id: number
  name: string
  n_cells: number
  channels: string[]
  gates: { path: string[]; count: number }[]
}

export type Point = [number, number]

async function request(url: string, init?: RequestInit): Promise<Response> {
  const response = await fetch(url, init)
  if (response.ok) return response
  const text = await response.text()
  let message = text
  try {
    const detail: unknown = JSON.parse(text).detail
    if (typeof detail === 'string') message = detail
  } catch {
    // Not JSON: show the text as it is.
  }
  throw new Error(message || `Request failed (${response.status})`)
}

async function column(response: Response): Promise<ReturnType<typeof tableFromIPC>> {
  return tableFromIPC(new Uint8Array(await response.arrayBuffer()))
}

export async function fetchSamples(signal?: AbortSignal): Promise<Sample[]> {
  return (await request('/api/samples', { signal })).json()
}

/** Interleaved x, y coordinates, ready to hand to the GPU. */
export async function fetchPositions(
  id: number, x: string, y: string, signal?: AbortSignal,
): Promise<Float32Array> {
  const query = new URLSearchParams({ x, y })
  const table = await column(await request(`/api/samples/${id}/points?${query}`, { signal }))
  const xs = table.getChild('x')!.toArray() as Float32Array
  const ys = table.getChild('y')!.toArray() as Float32Array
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
  const table = await column(await request(`/api/samples/${id}/gate-preview`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ x, y, vertices }),
  }))
  return table.getChild('member')!.toArray() as Uint8Array
}
