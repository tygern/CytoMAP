import type { Project } from '../api'
import { ColumnPicker } from '../ExplorerParts'
import { limitsConflict } from '../plotMath'
import { meaningOf, NumberInput, outdatedNote, readNumber, SavedInput, Toggle } from '../widgets'
import type { Appearance } from './useAppearance'
import { DENSITY, type Choices, type Draw } from './useChoices'
import type { Plot } from './usePlot'
import { COLOUR, NO_LIMITS, scaleName, type Scaling } from './useScaling'

/** Choose the kind of plot, its axes, what colours it, and a slice. */
export function AxesAndColour({ project, choices, scaling, appearance, plot }: {
  project: Project; choices: Choices; scaling: Scaling; appearance: Appearance; plot: Plot
}) {
  const { settings, set, available, names, axes } = choices
  const { bars, percent, smoothness, angles, setAngles, setStyles, change } = appearance
  const { models } = project
  const draw = settings.in3d ? 'points' : settings.draw
  return (
    <details open>
      <summary>Axes and colour</summary>
      <label>
        Draw as
        <select value={draw} disabled={settings.in3d} onChange={(e) => set({ draw: e.target.value as Draw })}>
          <option value="points">Points</option>
          <option value="histogram">Histogram</option>
          <option value="line">Smoothed line</option>
        </select>
      </label>
      {draw === 'histogram' && (
        <>
          <label>
            Number of bars
            <input type="range" min={10} max={200} step={5} value={bars} onChange={(e) => change({ bars: Number(e.target.value) })} />
          </label>
          <Toggle label="Show as % of each series" checked={percent} onChange={(on) => change({ percent: on })} />
        </>
      )}
      {draw === 'line' && (
        <>
          <label>
            Smoothing
            <input
              type="range" min={0.005} max={0.15} step={0.005} value={smoothness}
              onChange={(e) => change({ smoothness: Number(e.target.value) })}
            />
          </label>
          <p className="hint">Averages the vertical axis at each place along the horizontal axis.</p>
        </>
      )}
      {[...axes.keys()].filter((i) => i !== 1 || draw !== 'histogram').map((i) => (
        <label key={i}>
          {['Horizontal axis', 'Vertical axis', 'Depth axis'][i]}
          <ColumnPicker
            value={axes[i]} available={available} models={models}
            onChange={(id) => {
              set({ [(['x', 'y', 'z'] as const)[i]]: id })
              scaling.change(i, NO_LIMITS)
            }}
          />
        </label>
      ))}
      {!plot.curves && (
        <label>
          Colour by
          <ColumnPicker
            value={names.colour} available={available} models={models}
            first={<><option value="">Sample and cell type</option><option value={DENSITY}>Point density</option></>}
            onChange={(colour) => {
              set({ colour })
              setStyles((all) => Object.fromEntries(Object.entries(all).map(([id, style]) => [id, { ...style, plain: false }])))
              scaling.change(COLOUR, NO_LIMITS)
            }}
          />
        </label>
      )}
      {models.filter((m) => m.outdated && [names.x, names.y, names.colour, names.filterBy].includes(`label:${m.name}`))
        .map((m) => <p key={m.name} className="hint">{outdatedNote(m)}</p>)}
      <Toggle label="3D" checked={settings.in3d} onChange={(on) => set({ in3d: on })} />
      {settings.in3d && (
        <div className="extent">
          {['Turn', 'Tilt'].map((name, i) => (
            <label key={name}>
              {name} (degrees)
              <SavedInput
                label={`${name} in degrees`} value={String(angles[i])} number
                save={async (typed) => {
                  const v = readNumber(typed)
                  if (v === null || Number.isNaN(v)) return false
                  setAngles((all) => (i ? [all[0], Math.max(-90, Math.min(90, v))] : [v, all[1]]))
                  return true
                }}
              />
            </label>
          ))}
        </div>
      )}
      <label>
        Show a slice of
        <ColumnPicker
          value={names.filterBy} available={available} models={models} first={<option value="">Nothing</option>}
          onChange={(filterBy) => { set({ filterBy }); scaling.setSlider(null) }}
        />
      </label>
      {names.filterBy && plot.filterBy === names.filterBy && <Slice project={project} choices={choices} scaling={scaling} plot={plot} />}
    </details>
  )
}

function Slice({ project, choices: { names }, scaling: { slider, setSlider, drafts }, plot: { filterRange: [low, high] } }: {
  project: Project; choices: Choices; scaling: Scaling; plot: Plot
}) {
  const middle = slider?.middle ?? (low + high) / 2
  const meaning = slider?.meaning ?? meaningOf(names.filterBy, project.models)
  return (
    <div className="slice">
      <input
        type="range" aria-label="Middle of the slice" min={low} max={high} step={(high - low) / 200} value={middle}
        onChange={(e) => setSlider({ middle: Number(e.target.value), width: slider?.width ?? (high - low) / 5, meaning })}
      />
      <label>
        Thickness
        <NumberInput
          label="Thickness of the slice" strict drafts={drafts} value={slider?.width ?? null} placeholder="Everything"
          onChange={(width) => setSlider(width === null ? null : { middle, width, meaning })}
        />
      </label>
    </div>
  )
}

/** Set the limits, the direction and the kind of each scale. */
export function Scales({ choices, scaling, plot, straight }: {
  choices: Choices; scaling: Scaling; plot: Plot
  /** Whether a drawing in progress needs plain axes. */
  straight: boolean
}) {
  const { scales, inUse, drafts, choose } = scaling
  const { axes, what } = choices
  return (
    <details>
      <summary>Scales</summary>
      <table className="scales">
        <thead><tr><th /><th>From</th><th>To</th><th>Log</th><th>Flip</th></tr></thead>
        <tbody>
          {inUse.map((i) => {
            const title = scaleName(i)
            const { low, high, log, reverse } = scales[i]
            const limit = { strict: true, drafts, placeholder: 'Auto' }
            return (
              <tr key={i}>
                <th>{title}</th>
                <td><NumberInput label={`${title} from`} {...limit} value={low} onChange={(v) => choose(i, { low: v })} /></td>
                <td><NumberInput label={`${title} to`} {...limit} value={high} onChange={(v) => choose(i, { high: v })} /></td>
                <td>
                  <input
                    type="checkbox" aria-label={`${title} log scale`} disabled={straight && i < 2} checked={log}
                    onChange={(e) => choose(i, { log: e.target.checked })}
                  />
                </td>
                <td>
                  <input
                    type="checkbox" aria-label={`Flip ${title.toLowerCase()}`} checked={reverse}
                    onChange={(e) => choose(i, { reverse: e.target.checked })}
                  />
                </td>
              </tr>
            )
          })}
        </tbody>
      </table>
      {straight && (
        <p className="hint">Distances are measured in straight lines, so these axes cannot be logarithmic while you draw.</p>
      )}
      {scales.some((a) => a.log && [a.low, a.high].some((v) => v !== null && v <= 0)) && (
        <p className="hint">A log scale cannot show zero or less, so that limit is ignored.</p>
      )}
      {[...axes.keys(), ...(plot.colourBy ? [COLOUR] : [])].some((i) => limitsConflict(scales[i])) && (
        <p role="note" className="hint">
          From is more than To, so {plot.curves && limitsConflict(scales[0])
            ? `no ${what} are within the limits` : 'those limits are ignored'}.
        </p>
      )}
      {!plot.curves && (
        <Toggle label="Same scale on each axis" checked={scaling.isSquare(axes)} onChange={scaling.setSquare} />
      )}
    </details>
  )
}
