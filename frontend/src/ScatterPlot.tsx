import { OrthographicView } from '@deck.gl/core'
import { PathLayer, ScatterplotLayer } from '@deck.gl/layers'
import { DeckGL } from '@deck.gl/react'
import { useMemo } from 'react'
import type { Point } from './api'

interface Props {
  positions: Float32Array
  members: Uint8Array | null
  vertices: Point[]
  closed: boolean
  drawing: boolean
  onAddVertex: (point: Point) => void
}

const view = new OrthographicView({ id: 'plot', flipY: false })

function initialView(positions: Float32Array) {
  let [minX, minY, maxX, maxY] = [Infinity, Infinity, -Infinity, -Infinity]
  for (let i = 0; i < positions.length; i += 2) {
    const [x, y] = [positions[i], positions[i + 1]]
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue
    minX = Math.min(minX, x)
    maxX = Math.max(maxX, x)
    minY = Math.min(minY, y)
    maxY = Math.max(maxY, y)
  }
  if (minX > maxX) [minX, minY, maxX, maxY] = [0, 0, 1, 1]
  const extent = Math.max(maxX - minX, maxY - minY) || 1
  return {
    target: [(minX + maxX) / 2, (minY + maxY) / 2, 0] as [number, number, number],
    zoom: Math.log2(650 / extent),
    minZoom: -20,
    maxZoom: 20,
  }
}

function colours(count: number, members: Uint8Array | null): Uint8Array {
  const rgba = new Uint8Array(count * 4)
  for (let i = 0; i < count; i++) {
    rgba.set(members?.[i] ? [213, 94, 0, 220] : [60, 100, 150, members ? 50 : 120], i * 4)
  }
  return rgba
}

export function ScatterPlot({ positions, members, vertices, closed, drawing, onAddVertex }: Props) {
  const count = positions.length / 2
  const start = useMemo(() => initialView(positions), [positions])
  const data = useMemo(
    () => ({
      length: count,
      attributes: {
        getPosition: { value: positions, size: 2 },
        getFillColor: { value: colours(count, members), size: 4, normalized: true },
      },
    }),
    [positions, count, members],
  )

  const outline = closed ? [...vertices, vertices[0]] : vertices
  return (
    <DeckGL
      views={view}
      initialViewState={start}
      controller={{ doubleClickZoom: false }}
      getCursor={() => (drawing ? 'crosshair' : 'grab')}
      onClick={({ coordinate }) => {
        if (drawing && coordinate) onAddVertex([coordinate[0], coordinate[1]])
      }}
      layers={[
        new ScatterplotLayer({
          id: 'cells', data, radiusUnits: 'pixels', getRadius: 1, radiusMinPixels: 1,
        }),
        new PathLayer<Point[]>({
          id: 'outline', data: outline.length > 1 ? [outline] : [], getPath: (path) => path,
          getColor: [20, 20, 20], widthUnits: 'pixels', getWidth: 2,
        }),
        new ScatterplotLayer<Point>({
          id: 'vertices', data: vertices, getPosition: (point) => point,
          getFillColor: [20, 20, 20], radiusUnits: 'pixels', getRadius: 4,
        }),
      ]}
    />
  )
}
