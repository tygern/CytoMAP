import { useLayoutEffect, useRef, useState } from 'react'
import { describeError, type Point } from './api'
import { AxesAndColour, Scales } from './explorer/AxesAndScales'
import { csvOf, pictureKey, type Rows } from './explorer/exports'
import { Legend, PointDetails } from './explorer/Legend'
import { LooksSection } from './explorer/LooksSection'
import { drawingLines, OUTLINE_COLOUR } from './explorer/outlines'
import { SaveOutline } from './explorer/SaveOutline'
import { DrawingList, SurfaceList } from './explorer/SurfacesAndDrawings'
import { Toolbar } from './explorer/Toolbar'
import { useAppearance } from './explorer/useAppearance'
import { useChoices } from './explorer/useChoices'
import { useOutline } from './explorer/useOutline'
import { usePlot } from './explorer/usePlot'
import { unsureOf, usePoints } from './explorer/usePoints'
import { COLOUR, useScaling } from './explorer/useScaling'
import { useSurfaces } from './explorer/useSurfaces'
import { WhatToPlot } from './explorer/WhatToPlot'
import type { TryTo, Workspace } from './explorer/workspace'
import { SpotsDialog } from './ExplorerParts'
import { ImagePanel, type ImageLayer } from './ImagePanel'
import { PlotCanvas, type Series } from './PlotCanvas'
import { toPlot } from './plotMath'
import { savePicture, saveText, type PictureKind } from './saving'
import { sharedDeck } from './SharedDrawing'
import { meaningOf, NumbersChanged } from './widgets'

const NO_POINTS: Series[] = []

/** A plot of cells or neighbourhoods, with its own choice of samples and axes.
 *
 * Each step below uses only the ones before it: what was chosen, the points for that, what to draw for them, and
 * then the outline being drawn over it. Their effects run in the same order. */
export function Explorer(workspace: Workspace) {
  const { project, onEdit, onError, showing } = workspace
  const holder = useRef<HTMLDivElement>(null)
  const axes = useRef<SVGSVGElement>(null)
  const [box, setBox] = useState({ width: 0, height: 0 })
  useLayoutEffect(() => {
    const element = holder.current!
    const watcher = new ResizeObserver(() =>
      // A hidden tab has no size. Keep the last one, so that coming back changes nothing.
      element.clientWidth && setBox({ width: element.clientWidth, height: element.clientHeight }))
    watcher.observe(element)
    return () => watcher.disconnect()
  }, [])

  const choices = useChoices(project)
  const scaling = useScaling(project, choices)
  const appearance = useAppearance()
  const points = usePoints(workspace, choices, scaling.unsure, appearance.grey)
  const plot = usePlot(workspace, choices, scaling, appearance, points, box)
  const surfaces = useSurfaces(workspace, choices, points, plot)
  const [drawings, setDrawings] = useState<string[]>([])
  const outline = useOutline(workspace, choices, scaling, points, plot, (name) =>
    setDrawings((all) => [...new Set([...all, name])]))
  const [image, setImage] = useState<ImageLayer | null>(null)
  const [imageWaiting, setImageWaiting] = useState(false)

  const { samples, what } = choices
  const { loaded, items, ready, failed, settled } = points
  const { scales, in3d, curves, onTissue } = plot
  const { dark } = appearance
  const flipped = scaling.scales[COLOUR].reverse

  const tryTo: TryTo = (what, ...change) => {
    onError(null)
    onEdit(...change).catch((reason) => onError(`${what}. ${describeError(reason)}`))
  }
  const saveImage = (kind: PictureKind) => {
    savePicture('CytoMAP plot', kind, sharedDeck.current, axes.current, dark, pictureKey(choices, plot, appearance, flipped))
      .catch((reason) => onError(describeError(reason)))
  }
  const saveCsv = (rows: Rows) => saveText(
    rows === 'plotted' ? `CytoMAP plotted ${what}.csv` : 'CytoMAP rows of each series.csv',
    csvOf(rows, project, choices, loaded!, plot),
  )

  const shownDrawings = onTissue ? drawings.filter((d) => project.drawings[d] && d !== outline.redrawing) : []
  const outlines = [
    ...plot.lines, ...drawingLines(project, shownDrawings, plot),
    ...outline.parts.map((part, i) => ({ id: `part-${i}`, points: plot.show(part), colour: OUTLINE_COLOUR })),
  ]
  /** What people should know about the samples, and about the columns that are on the plot. */
  const warnings = (loaded ? samples : []).flatMap((s) =>
    ([...loaded!.axes, loaded!.colour, loaded!.filterBy].some((id) => unsureOf(s, id)) ? s.warnings : s.always))

  return (
    <div className="explorer">
      <section className="controls">
        <WhatToPlot project={project} choices={choices} appearance={appearance} onAdjust={outline.adjustGate} tryTo={tryTo} />
        <AxesAndColour project={project} choices={choices} scaling={scaling} appearance={appearance} plot={plot} />
        <Scales choices={choices} scaling={scaling} plot={plot} straight={outline.drawingOnly} />
        <LooksSection appearance={appearance} plot={plot} />
        <details>
          <summary>Surfaces, drawings and images</summary>
          <SurfaceList choices={choices} surfaces={surfaces} showMisplaced={!curves && settled} in3d={in3d} onError={onError} />
          <DrawingList
            project={project} shown={drawings} onShow={setDrawings} onTissue={onTissue} outline={outline} tryTo={tryTo}
          />
          <h3>Microscope image</h3>
          <ImagePanel onChange={setImage} onWaiting={setImageWaiting} />
        </details>
      </section>
      <div className="stage">
        <Toolbar
          choices={choices} scaling={scaling} points={points} plot={plot} outline={outline}
          waiting={!ready || surfaces.waiting || (imageWaiting && onTissue)} onPicture={saveImage} onCsv={saveCsv}
        />
        {scaling.doubtful.map(({ what, column, meaning, keep, clear }) => {
          const now = meaningOf(column, project.models)
          return (
            <NumbersChanged
              key={what} about={`chose the ${what}`} before={meaning ?? now} now={now}
              clear={`Clear the ${what}`} onKeep={() => keep(now)} onClear={clear}
            />
          )
        })}
        {warnings.map((warning) => <p key={warning} role="note" className="notes">{warning}</p>)}
        <div className="plot" ref={holder} data-ready={ready || undefined}>
          {items && box.width > 0 && (
            <PlotCanvas
              series={curves ? NO_POINTS : plot.series} scales={scales} labels={plot.titles} shapes={surfaces.drawn}
              outlines={outlines} vertices={settled && !in3d ? plot.show(outline.corners) as Point[] : []}
              closed={outline.closed} drawing={outline.tool !== null && ready && !in3d} dark={dark}
              size={box} showing={showing} axes={axes} angles={appearance.angles} onAngles={appearance.setAngles}
              picture={image && onTissue && !scales[0].settings.log && !scales[1].settings.log ? {
                url: image.url, opacity: image.opacity,
                bounds: [
                  toPlot(scales[0], image.extent[0]), toPlot(scales[1], image.extent[1]),
                  toPlot(scales[0], image.extent[2]), toPlot(scales[1], image.extent[3]),
                ],
              } : null}
              onClick={outline.click} onMoveVertex={outline.moveVertex}
              onPick={(id, index) => ready && points.setPicked({ series: id, at: plot.keptOf[id]?.[index] ?? index })}
            />
          )}
          {!items && !failed && <p className="loading">Loading…</p>}
          {items && !ready && !failed && <p className="stale updating" aria-hidden>Updating the plot…</p>}
          {failed && (
            <p role="alert" className="stale">
              {items ? 'This plot has not been updated. ' : ''}{failed} <button onClick={points.retry}>Try again</button>
            </p>
          )}
          {items && <Legend project={project} choices={choices} appearance={appearance} plot={plot} flipped={flipped} />}
          {loaded && points.picked && (
            <PointDetails loaded={loaded} picked={points.picked} plot={plot} what={what} onClose={() => points.setPicked(null)} />
          )}
        </div>
      </div>
      {outline.spots && (
        <SpotsDialog
          draft={outline.spots} onChange={outline.setSpots} onClose={() => outline.setSpots(null)} onSave={outline.saveSpots}
        />
      )}
      {outline.saving && <SaveOutline choices={choices} outline={outline} />}
    </div>
  )
}
