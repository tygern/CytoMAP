import { MARKERS, type Marker } from '../PlotCanvas'
import { COLOUR_MAPS } from '../plotMath'
import { ColourInput, NumberInput, Toggle } from '../widgets'
import type { Appearance, Style } from './useAppearance'
import type { Plot } from './usePlot'
import type { Item } from './usePoints'

/** Choose colours, sizes and markers, and the order of the series. */
export function LooksSection({ appearance, plot }: { appearance: Appearance; plot: Plot }) {
  const { map, size, opacity, noRegion, dark, change } = appearance
  const { ordered, colourModel } = plot
  return (
    <details>
      <summary>Appearance</summary>
      <label>
        Colours
        <select value={map} onChange={(e) => change({ map: e.target.value })}>
          {Object.keys(COLOUR_MAPS).map((m) => <option key={m}>{m}</option>)}
        </select>
      </label>
      <label>
        Point size
        <input type="range" min={0.5} max={10} step={0.5} value={size} onChange={(e) => change({ size: Number(e.target.value) })} />
      </label>
      <label>
        Opacity
        <input type="range" min={0.05} max={1} step={0.05} value={opacity} onChange={(e) => change({ opacity: Number(e.target.value) })} />
      </label>
      {colourModel && (
        <label className="beside">
          Colour outside any region
          <ColourInput label="Colour outside any region" value={noRegion} onChange={(colour) => change({ noRegion: colour })} />
        </label>
      )}
      <Toggle label="Dark background" checked={dark} onChange={(on) => change({ darkChoice: on })} />
      {ordered.length > 0 && <h3>Series, from back to front</h3>}
      {ordered.map((item, i) => {
        const move = (by: number) => {
          const ids = ordered.map((l) => l.id)
          ;[ids[i], ids[i + by]] = [ids[i + by], ids[i]]
          change({ order: ids })
        }
        return (
          <SeriesLook
            key={item.id} item={item} appearance={appearance} plot={plot}
            onBack={i === 0 ? null : () => move(-1)} onForward={i === ordered.length - 1 ? null : () => move(1)}
          />
        )
      })}
    </details>
  )
}

function SeriesLook({ item, appearance: { styles, setStyles }, plot: { colourBy, colourOf }, onBack, onForward }: {
  item: Item; appearance: Appearance; plot: Plot
  /** Move it one place, or null at the end of the list. */
  onBack: (() => void) | null; onForward: (() => void) | null
}) {
  const { name } = item
  const style = styles[item.id] ?? {}
  const change = (next: Style) => setStyles((all) => ({ ...all, [item.id]: { ...style, ...next } }))
  return (
    <div className="look">
      <div className="series">
        <input
          type="checkbox" aria-label={`Show ${name}`} checked={!style.hidden}
          onChange={(e) => change({ hidden: !e.target.checked })}
        />
        <input
          type="color" aria-label={`Colour of ${name}`} value={colourOf(item)}
          title={colourBy ? 'Use one colour for this series' : undefined}
          onChange={(e) => change({ colour: e.target.value, plain: Boolean(colourBy) })}
        />
        <span>{name}</span>
        <button aria-label={`Move ${name} back`} disabled={!onBack} onClick={() => onBack?.()}>↑</button>
        <button aria-label={`Move ${name} forward`} disabled={!onForward} onClick={() => onForward?.()}>↓</button>
      </div>
      <div className="series">
        <select
          aria-label={`Marker of ${name}`} value={style.marker ?? 'circle'}
          onChange={(e) => change({ marker: e.target.value as Marker })}
        >
          {MARKERS.map((m) => <option key={m} value={m}>{m[0].toUpperCase() + m.slice(1)}</option>)}
        </select>
        <NumberInput
          label={`Size of ${name}`} placeholder="Size" value={style.size ?? null}
          onChange={(s) => change({ size: s && s > 0 ? s : undefined })}
        />
        <NumberInput
          label={`Opacity of ${name}, %`} placeholder="Opacity"
          value={style.opacity === undefined ? null : Math.round(100 * style.opacity)}
          onChange={(v) => change({ opacity: v === null ? undefined : Math.min(100, Math.max(0, v)) / 100 })}
        />
        {(style.colour || style.plain) && (
          <button onClick={() => change({ colour: undefined, plain: false })} aria-label={`Reset the colour of ${name}`}>
            Reset colour
          </button>
        )}
      </div>
    </div>
  )
}
