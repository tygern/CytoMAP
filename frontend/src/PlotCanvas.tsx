import { OrbitView, OrthographicView, type Layer } from '@deck.gl/core'
import { BitmapLayer, LineLayer, PathLayer, ScatterplotLayer, SolidPolygonLayer, TextLayer } from '@deck.gl/layers'
import type { MjolnirGestureEvent } from 'mjolnir.js'
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type MouseEvent, type RefObject } from 'react'
import type { Point } from './api'
import { showDrawing } from './SharedDrawing'
import { rgba, ticks, type Scale } from './plotMath'

export interface Series {
  id: string
  /** Two or three plot positions for each point. */
  positions: Float32Array
  colours: Uint8Array | [number, number, number, number]
  size: number
  /** Size in plot units instead of pixels. */
  scaled?: boolean
  marker?: Marker
}
export interface Shape { id: string; corners: number[][]; faces: number[][]; colour: string; opacity: number }

export type Marker = 'circle' | 'square' | 'diamond' | 'triangle' | 'cross' | 'ring'

/** Which parts of a point to leave out, from its position between -1 and 1, to turn a circle into a marker. */
const CUTS: Record<Marker, string> = {
  circle: 'false',
  square: 'max(abs(p.x), abs(p.y)) > 0.71',
  diamond: 'abs(p.x) + abs(p.y) > 1.0',
  triangle: 'p.y < -0.5 || p.y > 1.0 - 1.732 * abs(p.x)',
  cross: 'min(abs(p.x), abs(p.y)) > 0.25',
  ring: 'length(p) < 0.6',
}
export const MARKERS = Object.keys(CUTS) as Marker[]
class MarkerLayer extends ScatterplotLayer {
  static layerName = 'MarkerLayer'
  getShaders() {
    const cut = CUTS[(this.props as unknown as { marker: Marker }).marker]
    return {
      ...super.getShaders(),
      inject: { 'fs:DECKGL_FILTER_COLOR': `vec2 p = geometry.uv; if (${cut}) discard;` },
    }
  }
}
/** A closed outline, or separate dots, or an open line, which may be filled in underneath. */
export interface Outline { id: string; points: number[][]; colour: string; kind?: 'dots' | 'line' | 'area' }
export interface Picture { url: string; bounds: [number, number, number, number]; opacity: number }

interface Props {
  series: Series[]
  scales: Scale[]
  labels: string[]
  shapes: Shape[]
  picture: Picture | null
  /** Finished outlines, in plot positions. */
  outlines: Outline[]
  /** The outline being drawn or adjusted. */
  vertices: Point[]
  closed: boolean
  drawing: boolean
  dark: boolean
  size: { width: number; height: number }
  /** Whether this plot's tab is the one on screen. */
  showing: boolean
  axes: RefObject<SVGSVGElement | null>
  onClick: (point: Point) => void
  onPick: (series: string, index: number) => void
  onMoveVertex: (index: number, point: Point) => void
  /** How far a 3D plot is turned and tilted, in degrees. */
  angles: [number, number]
  onAngles: (angles: [number, number]) => void
}

const LEFT = 74
const BOTTOM = 46
const EDGE = 10
const flat = new OrthographicView({ id: 'plot', flipY: false })
const orbit = new OrbitView({ id: 'plot', orbitAxis: 'Z' })
interface ViewState {
  target: [number, number, number]
  zoom: number
  minZoom: number
  maxZoom: number
  rotationX?: number
  rotationOrbit?: number
}

export function PlotCanvas(props: Props) {
  const { series, scales, labels, shapes, picture, outlines, vertices, closed, drawing, dark, size, axes, angles } = props
  const in3d = scales.length === 3
  const width = Math.max(size.width - LEFT - EDGE, 50)
  const height = Math.max(size.height - BOTTOM - EDGE, 50)
  const start = useCallback((): ViewState => {
    const zoom = Math.log2(Math.min(width / scales[0].size, height / scales[1].size) * 0.96)
    const target: ViewState['target'] = [
      scales[0].size / 2, scales[1].size / 2, in3d ? scales[2].size / 2 : 0,
    ]
    return in3d
      ? { target, zoom: zoom - 0.6, rotationX: angles[1], rotationOrbit: angles[0], minZoom: -20, maxZoom: 20 }
      : { target, zoom, minZoom: -20, maxZoom: 20 }
  }, [width, height, scales, in3d]) // eslint-disable-line react-hooks/exhaustive-deps
  const [view, setView] = useState<ViewState>(start)
  // Only start again when the axes really change, so that recolouring keeps the zoom.
  const key = JSON.stringify([scales, in3d, width === 50])
  const lastKey = useRef(key)
  const lastSize = useRef([width, height])
  useLayoutEffect(() => {
    if (key === lastKey.current && lastSize.current[0] === width && lastSize.current[1] === height) return
    lastKey.current = key
    lastSize.current = [width, height]
    setView(start())
  }, [key, start, width, height])

  useEffect(() => {
    setView((now) => (now.rotationOrbit === undefined ? now : { ...now, rotationOrbit: angles[0], rotationX: angles[1] }))
  }, [angles])

  const ink = dark ? '#f2f2f2' : '#1c2530'
  const across = in3d ? 3 : 2
  const pointLayers = useMemo(() => series.map((s) => new (s.marker && s.marker !== 'circle' ? MarkerLayer : ScatterplotLayer)({
    // A different marker is a different program, so it needs a new layer.
    id: `points-${s.marker ?? 'circle'}-${s.id}`,
    ...(s.marker && { marker: s.marker }),
    data: {
      length: s.positions.length / across,
      attributes: {
        getPosition: { value: s.positions, size: across },
        ...(s.colours instanceof Uint8Array && { getFillColor: { value: s.colours, size: 4 } }),
      },
    },
    getRadius: s.size,
    radiusUnits: s.scaled ? 'common' : 'pixels',
    radiusMinPixels: s.scaled ? 1 : 0,
    billboard: in3d,
    pickable: true,
    ...(!(s.colours instanceof Uint8Array) && { getFillColor: s.colours }),
    updateTriggers: { getFillColor: String(s.colours instanceof Uint8Array ? '' : s.colours), getRadius: s.size },
    // Layers cannot be used again once another plot has replaced them, so returning makes new ones.
  })), [series, across, in3d, props.showing]) // eslint-disable-line react-hooks/exhaustive-deps

  const outline = closed && vertices.length ? [...vertices, vertices[0]] : vertices
  const layers: (Layer | null | false)[] = [
    picture && !in3d && new BitmapLayer({
      id: 'picture', image: picture.url, bounds: picture.bounds, opacity: picture.opacity,
    }),
    ...pointLayers,
    ...shapes.map((shape) => shape.faces[0]?.length === 3
      ? new SolidPolygonLayer<number[]>({
        id: shape.id, data: shape.faces, _full3d: true, filled: true,
        getPolygon: (face) => face.map((i) => shape.corners[i]) as [number, number, number][],
        getFillColor: rgba(shape.colour, Math.round(255 * shape.opacity)), parameters: { depthWriteEnabled: false },
      })
      : new LineLayer<number[]>({
        id: shape.id, data: shape.faces, widthUnits: 'pixels', getWidth: 2,
        getSourcePosition: (face) => shape.corners[face[0]] as Point,
        getTargetPosition: (face) => shape.corners[face[1]] as Point,
        getColor: rgba(shape.colour, Math.round(255 * Math.min(1, shape.opacity + 0.3))),
      })),
    ...outlines.filter((o) => o.kind === 'area').map((o) => new SolidPolygonLayer<number[][]>({
      id: `${o.id}-area`, data: [[...o.points, [o.points.at(-1)![0], 0], [o.points[0][0], 0]]],
      getPolygon: (area) => area as Point[], getFillColor: rgba(o.colour, 50),
    })),
    ...outlines.map((o) => o.kind === 'dots'
      ? new ScatterplotLayer<number[]>({
        id: o.id, data: o.points, getPosition: (p) => p as Point, getFillColor: rgba(o.colour, 255),
        radiusUnits: 'pixels', getRadius: 5,
      })
      : new PathLayer<number[][]>({
        id: o.id, data: [o.kind ? o.points : [...o.points, o.points[0]]], getPath: (path) => path as Point[],
        getColor: rgba(o.colour, 255), widthUnits: 'pixels', getWidth: 2,
      })),
    new PathLayer<Point[]>({
      id: 'outline', data: outline.length > 1 ? [outline] : [], getPath: (path) => path,
      getColor: rgba(ink, 255), widthUnits: 'pixels', getWidth: 2,
    }),
    new ScatterplotLayer<Point>({
      id: 'vertices', data: vertices, getPosition: (point) => point, pickable: closed,
      getFillColor: rgba(ink, 255), radiusUnits: 'pixels', getRadius: 5,
      onDrag: ({ index, viewport }, event) => {
        const { offsetCenter } = event as MjolnirGestureEvent
        // The coordinate that deck.gl gives here is where the drag started, not where it is now.
        if (closed && viewport && offsetCenter) {
          const [x, y] = viewport.unproject([offsetCenter.x, offsetCenter.y])
          props.onMoveVertex(index, [x, y])
        }
        return true
      },
    }),
    ...(in3d ? frame(scales, labels, ink) : []),
  ]

  const visible = (axis: 0 | 1) => {
    const half = (axis ? height : width) / 2 / 2 ** view.zoom
    return [view.target[axis] - half, view.target[axis] + half]
  }
  const [dragging, setDragging] = useState(false)
  // deck.gl holds back clicks to look for double clicks, and loses some on slow computers. Corners
  // must never go missing, so drawing uses the browser's own clicks.
  const pressed = useRef<Point | null>(null)
  const draw = (event: MouseEvent<HTMLDivElement>) => {
    const from = pressed.current
    if (!drawing || !from || Math.hypot(event.clientX - from[0], event.clientY - from[1]) > 5) return
    const box = event.currentTarget.getBoundingClientRect()
    const scale = 2 ** view.zoom
    props.onClick([
      view.target[0] + (event.clientX - box.left - width / 2) / scale,
      view.target[1] - (event.clientY - box.top - height / 2) / scale,
    ])
  }
  const place = useRef<HTMLDivElement>(null)
  // After every change, hand the shared drawing its new contents.
  useLayoutEffect(() => {
    if (!props.showing) return
    showDrawing(place.current!, {
      onPointerDown: (event) => { pressed.current = [event.clientX, event.clientY] },
      onClick: draw,
      deck: {
        views: in3d ? orbit : flat,
        viewState: view,
        onViewStateChange: ({ viewState }) => setView(viewState as unknown as ViewState),
        controller: { doubleClickZoom: false, dragPan: !dragging },
        pickingRadius: 4,
        getCursor: ({ isDragging }) => (drawing ? 'crosshair' : isDragging ? 'grabbing' : 'grab'),
        onDragStart: ({ layer }) => setDragging(layer?.id === 'vertices'),
        onDragEnd: () => {
          if (!dragging && in3d) props.onAngles([Math.round(view.rotationOrbit!), Math.round(view.rotationX!)])
          setDragging(false)
        },
        onClick: ({ layer, index }) => {
          if (!drawing && layer?.id.startsWith('points-')) props.onPick(layer.id.slice(layer.id.indexOf('-', 7) + 1), index)
        },
        layers,
      },
    })
  })
  return (
    <div className="canvas" style={{ background: dark ? '#0c0c0f' : '#fff' }}>
      <div
        ref={place}
        style={{ position: 'absolute', left: in3d ? 0 : LEFT, top: in3d ? 0 : EDGE,
          width: in3d ? size.width : width, height: in3d ? size.height : height }}
      />
      {!in3d && (
        <svg ref={axes} className="axes" width={size.width} height={size.height} fill={ink} stroke="none">
          <rect x={LEFT} y={EDGE} width={width} height={height} fill="none" stroke={ink} strokeOpacity={0.5} />
          {ticks(scales[0], ...(visible(0) as [number, number])).map(({ at, label }, i) => {
            const x = LEFT + width / 2 + (at - view.target[0]) * 2 ** view.zoom
            return x >= LEFT - 1 && x <= LEFT + width + 1 && (
              <g key={i}>
                <line x1={x} x2={x} y1={EDGE + height} y2={EDGE + height + 5} stroke={ink} />
                <text x={x} y={EDGE + height + 17} textAnchor="middle">{label}</text>
              </g>
            )
          })}
          {ticks(scales[1], ...(visible(1) as [number, number])).map(({ at, label }, i) => {
            const y = EDGE + height / 2 - (at - view.target[1]) * 2 ** view.zoom
            return y >= EDGE - 1 && y <= EDGE + height + 1 && (
              <g key={i}>
                <line x1={LEFT - 5} x2={LEFT} y1={y} y2={y} stroke={ink} />
                <text x={LEFT - 8} y={y + 4} textAnchor="end">{label}</text>
              </g>
            )
          })}
          <text className="name" x={LEFT + width / 2} y={size.height - 9} textAnchor="middle">{labels[0]}</text>
          <text
            className="name" textAnchor="middle"
            transform={`translate(14 ${EDGE + height / 2}) rotate(-90)`}
          >
            {labels[1]}
          </text>
        </svg>
      )}
    </div>
  )
}

/** A box around a 3D plot, with the ends of each axis labelled. */
function frame(scales: Scale[], labels: string[], ink: string): Layer[] {
  const [w, h, d] = scales.map((s) => s.size)
  const corners = [0, 1, 2, 3, 4, 5, 6, 7].map((i) => [i & 1 ? w : 0, i & 2 ? h : 0, i & 4 ? d : 0])
  const edges = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]]
  const text = scales.flatMap((scale, axis) => {
    const flat = scale.size < 60
    const place = (at: number) => {
      const point: [number, number, number] = [0, 0, 0]
      point[axis] = at
      if (axis !== 1) point[1] = -0.05 * h
      if (axis === 1) point[0] = -0.05 * w
      return point
    }
    return [
      ...(flat ? [] : ticks(scale, 0, scale.size, 4)).map(({ at, label }) => ({ at: place(at), label, size: 11 })),
      { at: place(scale.size * 1.08 + (flat ? 40 : 0)), label: labels[axis], size: 14 },
    ]
  })
  return [
    new LineLayer<number[]>({
      id: 'frame', data: edges, getWidth: 1, widthUnits: 'pixels', getColor: rgba(ink, 110),
      getSourcePosition: (e) => corners[e[0]] as [number, number, number],
      getTargetPosition: (e) => corners[e[1]] as [number, number, number],
    }),
    new TextLayer<(typeof text)[number]>({
      id: 'frame-text', data: text, getText: (t) => t.label, getPosition: (t) => t.at,
      getSize: (t) => t.size, getColor: rgba(ink, 255), characterSet: 'auto',
    }),
  ]
}
