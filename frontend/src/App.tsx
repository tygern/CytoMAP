import { useEffect, useRef, useState } from 'react'
import { fetchPositions, fetchSamples, previewGate, type Point, type Sample } from './api'
import { ScatterPlot } from './ScatterPlot'

const message = (error: unknown) => (error instanceof Error ? error.message : String(error))
/** Find a tissue position channel such as "X", "PositionX" or "X_Position". */
const pick = (channels: string[], axis: 'x' | 'y', fallback: number) => {
  const pattern = new RegExp(`^(position[ _]?)?${axis}$|^${axis}[ _]?position$`, 'i')
  return channels.find((c) => pattern.test(c)) ?? channels[fallback] ?? channels[0]
}

export default function App() {
  const [samples, setSamples] = useState<Sample[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [selection, setSelection] = useState<{ id: number; x: string; y: string } | null>(null)
  const [positions, setPositions] = useState<Float32Array | null>(null)
  const [vertices, setVertices] = useState<Point[]>([])
  const [members, setMembers] = useState<Uint8Array | null>(null)
  const [drawing, setDrawing] = useState(false)
  const gateRequest = useRef(0)

  const clearGate = () => {
    gateRequest.current++
    setVertices([])
    setMembers(null)
    setDrawing(false)
  }

  const select = (sample: Sample, x?: string, y?: string) => {
    clearGate()
    setError(null)
    setPositions(null)
    setSelection({
      id: sample.id,
      x: x ?? pick(sample.channels, 'x', 0),
      y: y ?? pick(sample.channels, 'y', 1),
    })
  }

  useEffect(() => {
    const abort = new AbortController()
    fetchSamples(abort.signal).then(
      (loaded) => {
        setSamples(loaded)
        if (loaded.length) select(loaded[0])
      },
      (reason) => abort.signal.aborted || setError(message(reason)),
    )
    return () => abort.abort()
  }, [])

  useEffect(() => {
    if (!selection) return
    const abort = new AbortController()
    fetchPositions(selection.id, selection.x, selection.y, abort.signal).then(
      (loaded) => abort.signal.aborted || setPositions(loaded),
      (reason) => abort.signal.aborted || setError(message(reason)),
    )
    return () => abort.abort()
  }, [selection])

  const applyGate = async () => {
    if (!selection) return
    const current = ++gateRequest.current
    setDrawing(false)
    setError(null)
    try {
      const result = await previewGate(selection.id, selection.x, selection.y, vertices)
      if (current === gateRequest.current) setMembers(result)
    } catch (reason) {
      if (current === gateRequest.current) {
        setError(message(reason))
        setVertices([])
      }
    }
  }

  const sample = samples?.find((s) => s.id === selection?.id)
  const inside = members?.reduce((total, member) => total + member, 0)

  return (
    <div className="layout">
      <aside>
        <h1>CytoMAP</h1>
        {sample && selection && (
          <>
            <label>
              Sample
              <select value={sample.id} onChange={(e) => select(samples![Number(e.target.value)])}>
                {samples!.map((s) => <option key={s.id} value={s.id}>{s.name}</option>)}
              </select>
            </label>
            {(['x', 'y'] as const).map((axis) => (
              <label key={axis}>
                {axis === 'x' ? 'Horizontal axis' : 'Vertical axis'}
                <select
                  value={selection[axis]}
                  onChange={(e) => {
                    const next = { ...selection, [axis]: e.target.value }
                    select(sample, next.x, next.y)
                  }}
                >
                  {sample.channels.map((c) => <option key={c}>{c}</option>)}
                </select>
              </label>
            ))}
            <p>{sample.n_cells.toLocaleString()} cells</p>
            <div className="buttons">
              {drawing ? (
                <button onClick={applyGate} disabled={vertices.length < 3}>Finish gate</button>
              ) : (
                <button onClick={() => { clearGate(); setDrawing(true) }} disabled={!positions}>
                  Draw gate
                </button>
              )}
              <button onClick={clearGate} disabled={!drawing && !vertices.length}>Clear</button>
            </div>
            {drawing && <p>Click the plot to place at least three corners.</p>}
            {inside !== undefined && (
              <p role="status">
                {inside.toLocaleString()} cells in gate ({((100 * inside) / sample.n_cells).toFixed(1)}%)
              </p>
            )}
            {sample.gates.length > 0 && (
              <>
                <h2>Imported gates</h2>
                <ul>
                  {sample.gates.map(({ path, count }) => (
                    <li key={path.join('/')} style={{ paddingLeft: (path.length - 1) * 12 }}>
                      <span>{path.at(-1)}</span><span>{count.toLocaleString()}</span>
                    </li>
                  ))}
                </ul>
              </>
            )}
          </>
        )}
        {error && <p role="alert">{error}</p>}
      </aside>
      <main>
        {positions ? (
          <ScatterPlot
            positions={positions} members={members} vertices={vertices} drawing={drawing}
            closed={!drawing && vertices.length > 2}
            onAddVertex={(point) => setVertices((all) => [...all, point])}
          />
        ) : (
          !error && <p className="loading">Loading cells…</p>
        )}
      </main>
    </div>
  )
}
