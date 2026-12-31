import { removeDrawing, saveDrawing, type Project } from '../api'
import { CheckList, ColourInput, readNumber, SavedInput } from '../widgets'
import { OUTLINE_COLOUR } from './outlines'
import type { Choices } from './useChoices'
import type { OutlineInHand } from './useOutline'
import type { Surfaces } from './useSurfaces'
import type { TryTo } from './workspace'

/** Choose the surfaces to show, and how they look. */
export function SurfaceList({ choices: { samples }, surfaces, showMisplaced, in3d, onError }: {
  choices: Choices; surfaces: Surfaces
  /** Whether to say which surfaces need other axes. */
  showMisplaced: boolean
  in3d: boolean; onError: (message: string) => void
}) {
  const { names, chosen, setChosen, colourOf, change, misplaced } = surfaces
  return (
    <>
      <h3>Surfaces</h3>
      <CheckList
        label="Surfaces to show" chosen={chosen} onChange={setChosen}
        options={names.map((id) => ({ id, label: id }))}
        extra={(name) => {
          const own = samples.flatMap((s) => s.surfaces).find((x) => x.name === name)
          return own && (
            <span className="tools">
              <ColourInput label={`Colour of ${name}`} value={colourOf(name)} onChange={(colour) => void change(name, { colour })} />
              <SavedInput
                label={`Opacity of ${name}, %`} number value={String(Number((100 * own.opacity).toPrecision(6)))}
                save={async (typed) => {
                  const v = readNumber(typed)
                  if (v !== null && v >= 0 && v <= 100) return change(name, { opacity: v / 100 })
                  onError(`The opacity of ${name} was not changed. It should be from 0 to 100`)
                  return false
                }}
              />
              {own.colour && (
                <button
                  aria-label={`Reset the colour of ${name}`} title="Use the automatic colour"
                  onClick={() => void change(name, { colour: '' })}
                >
                  ↺
                </button>
              )}
            </span>
          )
        }}
      />
      {chosen.length > 0 && <p className="hint">The number is the opacity, in %.</p>}
      {showMisplaced && misplaced.map((s) => (
        <p key={s.name} className="hint">
          {s.name} needs {s.axes.join(', ')} on the axes{s.axes.length === 3 && !in3d ? ', in 3D' : ''}.
        </p>
      ))}
    </>
  )
}

/** Choose the drawings to show, or start one. */
export function DrawingList({ project, shown, onShow, onTissue, outline, tryTo }: {
  project: Project
  shown: string[]; onShow: (names: string[]) => void
  onTissue: boolean; outline: OutlineInHand; tryTo: TryTo
}) {
  const { begin, stop, adjustDrawing, typeSpots } = outline
  return (
    <>
      <h3>Spots and outlines</h3>
      <CheckList
        label="Drawings to show" chosen={shown} onChange={onShow}
        options={Object.keys(project.drawings).map((id) => ({ id, label: id }))}
        extra={(name) => {
          const own = project.drawings[name]
          return own && (
            <span className="tools">
              <ColourInput
                label={`Colour of ${name}`} value={own.colour || OUTLINE_COLOUR}
                onChange={(colour) => tryTo(
                  `${name} was not changed`, (revision) => saveDrawing(name, { ...own, colour, revision }), { harmless: true },
                )}
              />
              <button aria-label={`Edit ${name}`} title="Edit" onClick={() => adjustDrawing(name)}>✎</button>
              <button
                aria-label={`Remove ${name}`} title="Remove"
                onClick={() => window.confirm(`Remove ${name}?`)
                  && tryTo(`${name} was not removed`, (revision) => removeDrawing(name, revision))}
              >
                ✕
              </button>
            </span>
          )
        }}
      />
      {shown.some((d) => project.drawings[d]) && !onTissue && <p className="hint">Drawings are shown on X and Y.</p>}
      <p className="hint">Drawings are only for measuring distances. Use a gate to make a cell type.</p>
      <div className="buttons">
        <button onClick={() => begin('spots')}>Draw spots</button>
        <button onClick={() => begin('outlines')}>Draw outlines</button>
        <button onClick={() => { stop(); typeSpots([]) }}>Type spots…</button>
      </div>
    </>
  )
}
