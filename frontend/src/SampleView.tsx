import { useEffect, useRef, useState } from 'react'
import {
  describeError, fetchGateMembers, fetchPositions, previewGate, type Point, type Sample,
} from './api'
import { ScatterPlot } from './ScatterPlot'

/** Controls and plot for one sample. Give it a `key` so that switching sample starts afresh. */
export function SampleView({ sample }: { sample: Sample }) {
  const [axes, setAxes] = useState(() => ({
    x: sample.channels.includes('X') ? 'X' : sample.channels[0],
    y: sample.channels.includes('Y') ? 'Y' : (sample.channels[1] ?? sample.channels[0]),
  }))
  const [positions, setPositions] = useState<Float32Array | null>(null)
  const [members, setMembers] = useState<Uint8Array | null>(null)
  const [shownGate, setShownGate] = useState<number | null>(null)
  const [vertices, setVertices] = useState<Point[]>([])
  const [drawing, setDrawing] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const latest = useRef(0)

  useEffect(() => {
    const abort = new AbortController()
    fetchPositions(sample.id, axes.x, axes.y, abort.signal).then(
      (loaded) => abort.signal.aborted || setPositions(loaded),
      (reason) => abort.signal.aborted || setError(describeError(reason)),
    )
    return () => abort.abort()
  }, [sample.id, axes])

  const clearOutline = () => {
    setVertices([])
    setDrawing(false)
  }

  const highlight = async (load: () => Promise<Uint8Array>, gate: number | null) => {
    const current = ++latest.current
    setError(null)
    try {
      const loaded = await load()
      if (current !== latest.current) return
      setMembers(loaded)
      setShownGate(gate)
    } catch (reason) {
      if (current !== latest.current) return
      clearOutline()
      setError(describeError(reason))
    }
  }

  const clear = () => {
    latest.current++
    clearOutline()
    setMembers(null)
    setShownGate(null)
    setError(null)
  }

  const inside = members?.reduce((total, member) => total + member, 0)

  return (
    <>
      <section className="controls">
        {(['x', 'y'] as const).map((axis) => (
          <label key={axis}>
            {axis === 'x' ? 'Horizontal axis' : 'Vertical axis'}
            <select
              value={axes[axis]}
              onChange={(e) => {
                // An outline only makes sense on the axes it was drawn on.
                if (vertices.length) clear()
                setPositions(null)
                setAxes({ ...axes, [axis]: e.target.value })
              }}
            >
              {sample.channels.map((c) => <option key={c}>{c}</option>)}
            </select>
          </label>
        ))}
        <div className="buttons">
          {drawing ? (
            <button
              disabled={vertices.length < 3}
              onClick={() => {
                setDrawing(false)
                void highlight(() => previewGate(sample.id, axes.x, axes.y, vertices), null)
              }}
            >
              Finish outline
            </button>
          ) : (
            <button onClick={() => { clear(); setDrawing(true) }} disabled={!positions}>
              Draw outline
            </button>
          )}
          <button onClick={clear} disabled={!drawing && !members}>Clear</button>
        </div>
        {drawing && <p>Click the plot to place at least three corners.</p>}
        <p role="status">
          {inside === undefined
            ? `${sample.n_cells.toLocaleString()} cells`
            : `${inside.toLocaleString()} of ${sample.n_cells.toLocaleString()} cells (${
              ((100 * inside) / (sample.n_cells || 1)).toFixed(1)}%)`}
        </p>
        {error && <p role="alert">{error}</p>}
        {sample.gates.length > 0 && (
          <>
            <h2>Cell types</h2>
            <ul className="gates">
              {sample.gates.map(({ path, count }, index) => (
                <li key={path.join('/')} style={{ paddingLeft: (path.length - 1) * 12 }}>
                  <button
                    aria-pressed={shownGate === index}
                    onClick={() => {
                      if (shownGate === index) return clear()
                      clearOutline()
                      void highlight(() => fetchGateMembers(sample.id, index), index)
                    }}
                  >
                    <span>{path.at(-1)}</span><span>{count.toLocaleString()}</span>
                  </button>
                </li>
              ))}
            </ul>
          </>
        )}
      </section>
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
    </>
  )
}
