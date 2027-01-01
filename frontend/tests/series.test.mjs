// What is drawn from loaded points: node --test tests/*.test.mjs
import assert from 'node:assert/strict'
import { registerHooks } from 'node:module'
import { test } from 'node:test'

// The app's files leave out the ending of the files that they use, which Node needs.
registerHooks({
  resolve: (name, context, next) => next(/^\.{1,2}\//.test(name) && !/\.\w+$/.test(name) ? `${name}.ts` : name, context),
})
const { colourLimits, coloursOf, drawCurves, heightsOf, inSlice, positionsOf } = await import('../src/explorer/series.ts')
const { plainAxis } = await import('../src/plotMath.ts')

const scale = (low, high, size = 1000, more = {}) => ({ low, high, size, settings: { ...plainAxis, ...more } })
const column = (...values) => Float32Array.from(values)
const looks = { bars: 4, percent: false, smoothness: 0.01, map: 'Autumn', noRegion: '#000000' }

test('a slice holds the values on its edges', () => {
  const values = column(0.1, 0.2, 0.3, 0.4, 0.5, NaN)
  assert.deepEqual([...inSlice(values, { middle: 0.3, width: 0.2 })], [1, 2, 3])
  assert.deepEqual([...inSlice(values, { middle: 9, width: 1 })], [])
})

test('only the kept points are placed, each by its own values', () => {
  const columns = [column(0, 5, 10), column(1, 10, 100)]
  const scales = [scale(0, 10), scale(0, 2, 500, { log: true })]
  assert.deepEqual([...positionsOf(columns, null, scales)], [0, 0, 500, 250, 1000, 500])
  assert.deepEqual([...positionsOf(columns, Uint32Array.of(2, 0), scales)], [1000, 500, 0, 0])
  assert.deepEqual([...positionsOf([...columns, column(7, 8, 9)], Uint32Array.of(1), [...scales, scale(0, 10)])], [500, 250, 800])
})

test('the kept points have the colours of their own values', () => {
  const values = column(0, 100, 50)
  const green = (...args) => [...coloursOf(values, ...args)].filter((_, i) => i % 4 === 1)
  assert.deepEqual(green(null, 255, undefined, [0, 100], plainAxis, looks), [0, 255, 128])
  assert.deepEqual(green(Uint32Array.of(2, 0), 255, undefined, [0, 100], plainAxis, looks), [128, 0])
  const regions = { colours: ['#ff1100', '#002200'] }
  const found = coloursOf(column(1, 0, 2), Uint32Array.of(2, 0), 255, regions, [0, 1], plainAxis, looks)
  assert.deepEqual([...found], [0, 34, 0, 255, 255, 17, 0, 255])
})

test('colours use typed limits where they can', () => {
  const limits = (settings) => colourLimits([column(2, 50)], { ...plainAxis, ...settings })
  assert.deepEqual(limits({}), [2, 50])
  assert.deepEqual(limits({ low: 10 }), [10, 50])
  assert.deepEqual(limits({ low: 0, high: 20 }), [0, 20])
  assert.deepEqual(limits({ low: 0, high: 20, log: true }), [2, 20])
  assert.deepEqual(limits({ low: NaN, high: 20 }), [2, 20])
  assert.deepEqual(limits({ low: 30, high: 20 }), [2, 50])
})

test('bars are numbers of points, or a share of them all', () => {
  const item = { columns: [column(0, 1, 1, 2, 3, 4, 9)] }
  item.columns.push(item.columns[0])
  const used = Uint32Array.of(0, 1, 2, 4, 5, 6)
  const heights = (more) => [...heightsOf(item, used, 20, 'histogram', scale(0, 4), { ...looks, ...more })]
  assert.deepEqual(heights(), [1, 2, 0, 2])
  assert.deepEqual(heights({ percent: true }), [5, 10, 0, 10])
})

test('a histogram is drawn from zero to its tallest bar', () => {
  const along = scale(0, 4)
  const { scales, lines } = drawCurves([{ id: 'a', colour: '#123456', values: column(1, 4) }], 'histogram', [along, scale(3, 9, 700)], 2)
  assert.equal(scales[0], along)
  assert.deepEqual([scales[1].low, scales[1].high, scales[1].size], [0, 4, 700])
  assert.deepEqual(lines, [{ id: 'curve-a', colour: '#123456', kind: 'area', points: [[0, 175], [500, 175], [500, 700], [1000, 700]] }])
})

test('an average has gaps where there is nothing to average', () => {
  const values = column(0, 10, NaN, NaN, 5, 5, NaN, 7)
  const { lines } = drawCurves([{ id: 'a', colour: '#123456', values }], 'average', [scale(0, 1), scale(0, 1, 700)], 2)
  assert.deepEqual(lines.map((l) => l.points), [[[62.5, 0], [187.5, 700]], [[562.5, 350], [687.5, 350]]])
  assert.deepEqual(lines.map((l) => l.kind), ['line', 'line'])
})
