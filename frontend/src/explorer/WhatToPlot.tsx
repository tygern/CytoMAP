import { removeGate, renameGate, type DataType, type Gate, type Project } from '../api'
import { renaming } from '../edits'
import { GateMenu } from '../ExplorerParts'
import { CheckList, key, meaningOf, mixedNote, outdatedNote, shared, Toggle } from '../widgets'
import type { Appearance } from './useAppearance'
import type { Choices } from './useChoices'
import type { TryTo } from './workspace'

const KINDS: { id: DataType; label: string }[] = [
  { id: 'cells', label: 'Cells' },
  { id: 'raster', label: 'Raster neighbourhoods' },
  { id: 'cell', label: 'Cell centred neighbourhoods' },
]

/** Choose the samples, the kind of row, the cell types and the regions. */
export function WhatToPlot({ project, choices, appearance, onAdjust, tryTo }: {
  project: Project; choices: Choices; appearance: Appearance; onAdjust: (gate: Gate) => void; tryTo: TryTo
}) {
  const { settings, set, samples, data, available, model, region } = choices
  const radii = data !== 'cells' ? [...new Set(samples.map((s) => s[data]!.radius))] : []
  return (
    <>
      {project.samples.length > 1 && (
        <details open>
          <summary>Samples</summary>
          <CheckList
            label="Samples to plot" chosen={samples.map((s) => String(s.id))}
            options={project.samples.map((s) => ({ id: String(s.id), label: s.name }))}
            onChange={(ids) => {
              if (ids.length) set({ samples: ids.map(Number) })
            }}
          />
        </details>
      )}
      <details open>
        <summary>What to plot</summary>
        {KINDS.some(({ id }) => id !== 'cells' && shared(samples, id).ready) && (
          <select aria-label="Rows to plot" value={data} onChange={(e) => set({ data: e.target.value as DataType, colour: '' })}>
            {KINDS.filter(({ id }) => shared(samples, id).ready).map((k) => <option key={k.id} value={k.id}>{k.label}</option>)}
          </select>
        )}
        {available.mixed.length > 0 && <p className="hint">{mixedNote(available.mixed)}</p>}
        {radii.length > 1 && <p className="hint">These samples have different radii: {radii.join(', ')}.</p>}
        <h3>Cell types</h3>
        <ul className="gates" aria-label="Cell types">
          {available.gates.map((path) => (
            <CellType key={key(path)} path={path} choices={choices} onAdjust={onAdjust} tryTo={tryTo} />
          ))}
        </ul>
        {!available.gates.length && <p className="hint">Draw a gate to make a cell type.</p>}
        {available.gates.length > 1 && <p className="hint">Hold Shift to choose several.</p>}
        {available.labels.length > 0 && (
          <label>
            Only regions from
            <select value={model?.name ?? ''} onChange={(e) => set({ model: e.target.value, regions: [] })}>
              <option value="">Everything</option>
              {available.labels.map((l) => (
                <option key={l} value={l}>{l}{project.models.find((m) => m.name === l)?.outdated ? ' (out of date)' : ''}</option>
              ))}
            </select>
          </label>
        )}
        {model?.outdated && <p className="hint">{outdatedNote(model)}</p>}
        {model && (
          <CheckList
            label="Regions to plot" chosen={settings.regions.map(String)}
            options={model.names.map((n, i) => ({ id: String(i + 1), label: n }))}
            onChange={(ids) => set({
              regions: ids.map(Number), meaning: region ? settings.meaning : meaningOf(`label:${model.name}`, project.models),
            })}
          />
        )}
        {choices.narrowed && (
          <Toggle label="Show the rest in grey" checked={appearance.grey} onChange={(grey) => appearance.change({ grey })} />
        )}
      </details>
    </>
  )
}

function CellType({ path, choices, onAdjust, tryTo }: {
  path: string[]; choices: Choices; onAdjust: (gate: Gate) => void; tryTo: TryTo
}) {
  const { set, samples, ids, types } = choices
  const id = key(path)
  const name = path.at(-1)!
  const own = samples.map((s) => s.gates.find((g) => key(g.path) === id)!)
  const drawn = own.find((g) => g.axes)
  const number = own.reduce((n, g) => n + g.count, 0)
  const where = samples.length === 1 ? samples[0].name : `${samples.length} samples`

  const rename = () => {
    const next = window.prompt(`New name for ${name} in ${where}`, name)
    if (next) {
      tryTo(`${name} was not renamed ${next}`, renaming((revision, agreed) =>
        renameGate({ samples: ids, path, name: next, revision, agreed })))
    }
  }
  const remove = () => {
    // Some may be in only one of the samples, and so not in the list here.
    const inner = [...new Set(samples.flatMap((s) => s.gates.map((g) => key(g.path))).filter((g) => g.startsWith(`${id}/`)))]
    const all = inner.slice(0, 10).map((g) => {
      const having = samples.filter((s) => s.gates.some((o) => key(o.path) === g))
      return `${g.slice(id.length + 1)}${having.length < samples.length ? ` (only in ${having.map((s) => s.name).join(', ')})` : ''}`
    })
    if (inner.length > 10) all.push(`${inner.length - 10} more`)
    const more = inner.length ? `, and everything inside it: ${all.join(', ')}` : ''
    if (window.confirm(`Remove ${name} from ${where}${more}? The cells are kept.`))
      tryTo(`${name} was not removed`, (revision) => removeGate(ids, path, revision))
  }

  return (
    <li style={{ paddingLeft: (path.length - 1) * 12 }}>
      <button
        aria-pressed={types.includes(id)}
        onClick={(e) => {
          const others = e.shiftKey || e.metaKey || e.ctrlKey ? types.filter((t) => t !== id) : []
          set({ types: types.includes(id) ? others : [...others, id] })
        }}
      >
        <span>{name}</span><span>{number.toLocaleString()}</span>
      </button>
      <GateMenu
        name={name}
        adjust={!drawn ? 'no' : drawn.axes!.every((a) => samples.every((s) => s.channels.includes(a))) ? 'yes' : 'missing'}
        onEdit={() => onAdjust(drawn!)} onRename={rename} onRemove={remove}
      />
    </li>
  )
}
