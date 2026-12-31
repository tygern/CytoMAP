import { SaveDialog } from '../ExplorerParts'
import { key } from '../widgets'
import type { Choices } from './useChoices'
import type { OutlineInHand } from './useOutline'

/** Ask for a name for the outline in hand, and say what will be made from it. */
export function SaveOutline({ choices: { data, what, samples }, outline }: { choices: Choices; outline: OutlineInHand }) {
  const { drawingOnly, parents, ignored, unshown, inside } = outline
  const within = parents.map(key)
  const about = drawingOnly ? 'Used for measuring distances in every sample.'
    : data === 'cells'
      ? `Made ${within.length ? `inside ${within.join(' and ')}` : 'from all cells'} in ${
        samples.length === 1 ? samples[0].name : `${samples.length} samples`}.`
      : `${within.length ? `Made from neighbourhoods that contain ${within.join(' or ')}. ` : ''}Can be used in any analysis of regions.`
  return (
    <SaveDialog
      title={drawingOnly ? 'Save drawing' : data === 'cells' ? 'Save as a cell type' : 'Save as a region'}
      initial={outline.suggested}
      about={[about, ...(drawingOnly ? [] : ignored), ...(unshown ? [`${unshown}.`] : [])].join(' ')}
      problem={!drawingOnly && typeof inside === 'string' ? `CytoMAP could not count the ${what} inside: ${inside}` : undefined}
      onClose={() => outline.setSaving(false)} onSave={outline.save}
    />
  )
}
