import Plotly from 'plotly.js-dist-min'
import { useEffect, useRef, useState } from 'react'
import { workspaceName, type Source } from './edits'
import { cancelJob, fetchTable, type Job, type Result } from './api'
import { NumberInput, Toggle } from './widgets'

/** `from` is the workspace that it was made from, if another has been opened since. */
export function JobView({ job, from }: { job: Job; from?: Source }) {
  if (job.status === 'running') {
    return (
      <div className="running">
        <h2>{job.title}</h2>
        <progress max={1} value={job.fraction || undefined} />
        <p role="status">{job.message || 'Working…'}</p>
        <button onClick={() => void cancelJob(job.id)}>Stop</button>
      </div>
    )
  }
  if (!job.result) {
    return (
      <div className="running">
        <h2>{job.title}</h2>
        <p role="alert">{job.status === 'cancelled' ? 'Stopped before it finished.' : job.message}</p>
      </div>
    )
  }
  return <ResultView job={job} result={job.result} from={from} />
}

function ResultView({ job, result, from }: { job: Job; result: Result; from?: Source }) {
  const empty = !result.figures.length && !result.tables.length && !result.notes.length
  // CytoMAP keeps only the latest results, so keep whole tables here for as long as this one is open.
  const [files, setFiles] = useState<({ url: string; name: string } | null)[]>([])
  const count = result.tables.length
  /** For the names of saved files. */
  const prefix = from === undefined ? '' : `Earlier workspace ${workspaceName(from)} - `
  useEffect(() => {
    let current = true
    const made: string[] = []
    void Promise.all(Array.from({ length: count }, (_, i) => fetchTable(job.id, i).then(
      (file) => {
        if (current) made.push(file.url)
        else URL.revokeObjectURL(file.url)
        return file
      },
      () => null,
    ))).then((found) => { if (current) setFiles(found) })
    return () => { current = false; made.forEach((url) => URL.revokeObjectURL(url)) }
  }, [job.id, count])
  return (
    <div className="results">
      <h2>{job.title}</h2>
      {from !== undefined && <p role="note" className="notes">This is from an earlier workspace, {workspaceName(from)}{from.unsaved && ', with changes that were not saved then'}. It is not from the file that is open now.</p>}
      {result.notes.length > 0 && <ul className="notes">{result.notes.map((n) => <li key={n}>{n}</li>)}</ul>}
      {empty && <p>Done.</p>}
      <div className="figures">
        {result.figures.map((figure, i) => <Figure key={i} figure={figure} prefix={prefix} />)}
      </div>
      {result.tables.map((table, i) => (
        <details key={i} className="table" open={!result.figures.length || undefined}>
          <summary>
            {table.title}
            <a href={files[i]?.url ?? `/api/jobs/${job.id}/tables/${i}`} download={files[i] ? prefix + files[i].name : true} hidden={Boolean(prefix) && !files[i]} onClick={(e) => e.stopPropagation()}>Save as CSV</a>
          </summary>
          <div className="scroll">
            <table>
              <thead><tr>{table.columns.map((c, j) => <th key={j}>{c}</th>)}</tr></thead>
              <tbody>
                {table.rows.map((row, j) => (
                  <tr key={j}>{row.map((cell, k) => <td key={k}>{show(cell)}</td>)}</tr>
                ))}
              </tbody>
            </table>
          </div>
          {table.n_rows > table.rows.length && (
            <p className="hint">First {table.rows.length} of {table.n_rows.toLocaleString()} rows. Save as CSV to get them all.</p>
          )}
        </details>
      ))}
    </div>
  )
}

const show = (value: unknown) =>
  typeof value === 'number'
    ? Number.isInteger(value) ? value.toLocaleString() : String(Number(value.toPrecision(4)))
    : value === null ? '–' : String(value)

type Axis = 'xaxis' | 'yaxis'

/** One chart. It is only drawn once scrolled into view, since there can be dozens. */
function Figure({ figure, prefix }: { figure: Result['figures'][number]; prefix: string }) {
  const holder = useRef<HTMLDivElement>(null)
  const [visible, setVisible] = useState(false)
  const [legend, setLegend] = useState((figure.layout as { showlegend?: boolean }).showlegend ?? (figure.data as unknown[]).length > 1)
  const layout = figure.layout as Record<string, Record<string, unknown>>
  const title = String(layout.title?.text ?? 'Figure')
  // Another workspace may be opened after this is drawn.
  const name = useRef('')
  useEffect(() => { name.current = prefix + title })
  const hasHeatmap = (figure.data as { type?: string }[])[0]?.type === 'heatmap'

  useEffect(() => {
    const element = holder.current!
    const watcher = new IntersectionObserver(([entry]) => entry.isIntersecting && setVisible(true), { rootMargin: '400px' })
    watcher.observe(element)
    return () => watcher.disconnect()
  }, [])

  useEffect(() => {
    if (!visible) return
    const element = holder.current!
    void Plotly.newPlot(element, figure.data as Plotly.Data[], {
      margin: { l: 60, r: 20, t: 46, b: 50 }, font: { family: 'system-ui, sans-serif', size: 12 },
      hovermode: 'closest', legend: { itemsizing: 'constant' }, ...(figure.layout as Partial<Plotly.Layout>),
      title: { text: title, font: { size: 15 } },
    }, {
      responsive: true, displaylogo: false, editable: false,
      modeBarButtonsToRemove: ['toImage', 'lasso2d', 'select2d'],
      modeBarButtonsToAdd: (['svg', 'png'] as const).map((format) => ({
        name: format, title: `Save as ${format.toUpperCase()}`, icon: format === 'svg' ? Plotly.Icons['camera-retro'] : Plotly.Icons.disk,
        click: (plot) => void Plotly.downloadImage(plot, {
          format, filename: name.current, scale: format === 'png' ? 3 : 1, width: element.clientWidth, height: element.clientHeight,
        }),
      })),
    })
    return () => Plotly.purge(element)
  }, [visible, figure]) // eslint-disable-line react-hooks/exhaustive-deps

  const change = (update: Record<string, unknown>) => void Plotly.relayout(holder.current!, update as Partial<Plotly.Layout>)
  return (
    <section className="figure" aria-label={title}>
      <div ref={holder} className="chart" />
      {visible && (
        <details>
          <summary>Adjust</summary>
          <label>Title<input defaultValue={title} onChange={(e) => change({ 'title.text': e.target.value })} /></label>
          {(['xaxis', 'yaxis'] as Axis[]).map((axis) => <AxisControls key={axis} axis={axis} onChange={change} chart={holder} />)}
          {hasHeatmap && <ColourLimits chart={holder} />}
          <Toggle label="Show legend" checked={legend} onChange={(on) => { setLegend(on); change({ showlegend: on }) }} />
        </details>
      )}
    </section>
  )
}

function AxisControls({ axis, chart, onChange }: {
  axis: Axis
  chart: React.RefObject<HTMLDivElement | null>
  onChange: (update: Record<string, unknown>) => void
}) {
  const [low, setLow] = useState<number | null>(null)
  const [high, setHigh] = useState<number | null>(null)
  const name = axis === 'xaxis' ? 'Horizontal' : 'Vertical'
  const current = () => (chart.current as unknown as { layout: Record<Axis, { range: number[] }> }).layout[axis]
  const isLog = () => (chart.current as unknown as { _fullLayout: Record<Axis, { type: string }> })._fullLayout[axis].type === 'log'
  const [refused, setRefused] = useState(false)
  const limit = (from: number | null, to: number | null) => {
    setLow(from)
    setHigh(to)
    // Plotly takes the ends of a log axis as powers of ten.
    const log = isLog()
    const bad = log && [from, to].some((v) => v !== null && v <= 0)
    setRefused(bad)
    if (bad) return
    if (from !== null && to !== null) onChange({ [`${axis}.range`]: log ? [Math.log10(from), Math.log10(to)] : [from, to] })
    else if (from === null && to === null) onChange({ [`${axis}.autorange`]: true })
  }
  return (
    <div className="axis">
      <b>{name}</b>
      <NumberInput label={`${name} from`} placeholder="From" value={low} onChange={(v) => limit(v, high)} />
      <NumberInput label={`${name} to`} placeholder="To" value={high} onChange={(v) => limit(low, v)} />
      <button type="button" onClick={() => onChange({ [`${axis}.range`]: current().range.toReversed() })}>Flip</button>
      {refused && <p className="hint">A log axis cannot show zero or less.</p>}
    </div>
  )
}

function ColourLimits({ chart }: { chart: React.RefObject<HTMLDivElement | null> }) {
  const [low, setLow] = useState<number | null>(null)
  const [high, setHigh] = useState<number | null>(null)
  const apply = (from: number | null, to: number | null) => {
    setLow(from)
    setHigh(to)
    if (from !== null && to !== null && from < to)
      void Plotly.restyle(chart.current!, { zmin: from, zmax: to } as unknown as Plotly.Data, [0])
  }
  return (
    <div className="axis">
      <b>Colour</b>
      <NumberInput label="Colour from" placeholder="From" value={low} onChange={(v) => apply(v, high)} />
      <NumberInput label="Colour to" placeholder="To" value={high} onChange={(v) => apply(low, v)} />
    </div>
  )
}
