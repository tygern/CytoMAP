// The sums behind the plots: node --test tests/
// Answers are worked out by hand, or by slow and simple code here. None of them come from the app.
import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  averageAlong, colourByRegion, colourByValue, COLOUR_MAPS, countAlong, curvedPieces, fromPlot, insideOutline,
  limitsConflict, makeScales, plainAxis, range, seriesColour, ticks, toPlot, unseenRows, withinLimits,
} from '../src/plotMath.ts'

const near = (found, expected, within = 1e-9) =>
  assert.ok(Math.abs(found - expected) <= within, `${found} should be ${expected}`)
const scale = (low, high, more = {}) => ({ low, high, size: 1000, settings: { ...plainAxis, ...more } })
const column = (...values) => Float32Array.from(values)
/** Random numbers that are the same every time. */
function randomFrom(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32
  }
}

test('values are placed along the axis', () => {
  near(toPlot(scale(10, 30), 15), 250)
  near(toPlot(scale(10, 30, { reverse: true }), 15), 750)
  near(toPlot(scale(0, 3, { log: true }), 100), 2000 / 3)
  near(toPlot(scale(0, 3, { log: true, reverse: true }), 100), 1000 / 3)
  assert.equal(toPlot(scale(0, 3, { log: true }), 0), -Infinity)
})

test('a place on the plot turns back into the same value', () => {
  for (const log of [false, true]) {
    for (const reverse of [false, true]) {
      for (const value of [1, 3.7, 250, 999]) near(fromPlot(scale(-1, 3, { log, reverse }), toPlot(scale(-1, 3, { log, reverse }), value)), value, 1e-6)
    }
  }
})

test('the range leaves out what has no place', () => {
  assert.deepEqual(range([column(3, NaN, -2), column(8, Infinity)]), [-2, 8])
  assert.deepEqual(range([column(0, -5, 2, 8)], true), [2, 8])
  assert.deepEqual(range([column(NaN)]), [0, 1])
  assert.deepEqual(range([column(0)], true), [1, 10])
  assert.deepEqual(range([column(5, 5)]), [4, 6])
  assert.deepEqual(range([column(4)], true), [2, 8])
})

test('square axes give both the same scale', () => {
  const [x, y] = makeScales([
    { columns: [column(0, 200)], settings: plainAxis }, { columns: [column(50, 100)], settings: plainAxis },
  ], true)
  assert.deepEqual([x.low, x.high, x.size], [0, 200, 1000])
  assert.deepEqual([y.low, y.high, y.size], [50, 100, 250])
  const away = makeScales([1000, 400].map((low) => ({ columns: [column(low, low + low / 2)], settings: plainAxis })), true)
  assert.deepEqual(away.map((s) => s.size), [1000, 400])
  const free = makeScales([
    { columns: [column(0, 200)], settings: plainAxis }, { columns: [column(1, 100)], settings: { ...plainAxis, log: true } },
  ], false)
  assert.deepEqual(free.map((s) => s.size), [1000, 700])
  assert.deepEqual([free[1].low, free[1].high], [0, 2])
})

test('typed limits are used, with room if they leave none', () => {
  const ends = (settings, ...values) => {
    const [{ low, high }] = makeScales([{ columns: [column(...values)], settings: { ...plainAxis, ...settings } }], false)
    return [low, high]
  }
  assert.deepEqual(ends({ low: 5, high: 50 }, 0, 100), [5, 50])
  assert.deepEqual(ends({ low: 5 }, 0, 100), [5, 100])
  assert.deepEqual(ends({ low: 1, high: 1000, log: true }, 10, 100), [0, 3])
  assert.deepEqual(ends({ low: 0, log: true }, 10, 100), [1, 2]) // Zero has no place on a log axis.
  assert.deepEqual(ends({ low: 200 }, 0, 100), [200, 220]) // Everything is below it.
  assert.deepEqual(ends({ high: -200 }, 0, 100), [-220, -200])
  assert.deepEqual(ends({ low: 50, high: 50 }, 0, 100), [45, 55])
  assert.deepEqual(ends({ low: 9, high: 3 }, 0, 100), [0, 100]) // The wrong way round, so not used.
  assert.ok(limitsConflict({ ...plainAxis, low: 9, high: 3 }))
  assert.ok(!limitsConflict({ ...plainAxis, low: 3, high: 3 }))
  assert.ok(!limitsConflict({ ...plainAxis, low: 3, high: -1, log: true }))
})

test('a value at a limit is within it', () => {
  const within = withinLimits({ ...plainAxis, low: 0.1, high: 0.2 })
  const [low, high] = column(0.1, 0.2) // As values arrive, with less precision than was typed.
  assert.deepEqual([low, high, 0.15, 0.05, 0.21].map(within), [true, true, true, false, false])
  assert.ok(withinLimits(plainAxis)(-1e30))
})

test('ticks are round numbers in their own places', () => {
  const labels = (...given) => ticks(...given).map((t) => t.label)
  assert.deepEqual(labels(scale(0, 100), 0, 1000), ['0', '20', '40', '60', '80', '100'])
  assert.deepEqual(labels(scale(-1, 1), 0, 1000), ['-1.0', '-0.8', '-0.6', '-0.4', '-0.2', '0', '0.2', '0.4', '0.6', '0.8', '1.0'])
  assert.deepEqual(labels(scale(0.1, 0.13), 0, 1000), ['0.100', '0.105', '0.110', '0.115', '0.120', '0.125', '0.130'])
  assert.deepEqual(labels(scale(0, 2, { log: true }), 0, 1000), ['1', '2', '5', '10', '20', '50', '100'])
  assert.deepEqual(labels(scale(0, 4, { log: true }), 0, 1000), ['1', '10', '100', '1000', '10000'])
  assert.deepEqual(labels(scale(0, 20, { log: true }), 0, 1000).length, 7) // Every third power.
  assert.deepEqual(labels(scale(1, 1.5, { log: true }), 0, 1000), ['10', '15', '20', '25', '30'])
  assert.deepEqual(labels(scale(0, 4e6), 0, 1000), ['0', '500000', '1.0e+6', '1.5e+6', '2.0e+6', '2.5e+6', '3.0e+6', '3.5e+6', '4.0e+6'])
  assert.deepEqual(labels(scale(0, 0.0001), 0, 1000)[1], '2e-5')
  assert.deepEqual(labels(scale(0, 100), 500, 500), [])
  for (const settings of [{}, { reverse: true }, { log: true }]) {
    const s = scale(1, 3, settings)
    const found = ticks(s, 100, 900)
    assert.ok(found.length >= 3)
    for (const { at, label } of found) {
      near(at, toPlot(s, Number(label)), 1e-6)
      assert.ok(at > 99 && at < 901)
    }
  }
})

test('no two ticks have the same label, whatever the range', () => {
  const random = randomFrom(1)
  for (let i = 0; i < 3000; i++) {
    const low = (random() - 0.5) * 10 ** (random() * 12 - 4)
    const s = scale(low, low + 10 ** (random() * 10 - 4))
    const labels = ticks(s, 0, 1000).map((t) => t.label)
    assert.ok(labels.length >= 3 && labels.length <= 12, `${s.low} to ${s.high}: ${labels}`)
    assert.equal(new Set(labels).size, labels.length, `${s.low} to ${s.high}: ${labels}`)
  }
})

test('inside an outline matches adding up the angles to its corners', () => {
  const outline = [[0, 0], [10, 0], [10, 10], [5, 3], [0, 10]] // With a notch in the top.
  const random = randomFrom(2)
  let count = 0
  for (let i = 0; i < 2000; i++) {
    const [x, y] = [random() * 14 - 2, random() * 14 - 2]
    let turned = 0
    outline.forEach(([ax, ay], j) => {
      const [bx, by] = outline[(j + 1) % outline.length]
      turned += Math.atan2((ax - x) * (by - y) - (ay - y) * (bx - x), (ax - x) * (bx - x) + (ay - y) * (by - y))
    })
    const inside = Math.abs(turned) > Math.PI
    assert.equal(insideOutline(x, y, outline), inside, `${x}, ${y}`)
    count += inside
  }
  near(count / 2000, 65 / 196, 0.04) // Its share of the area.
})

test('straight edges bend on a log axis', () => {
  const scales = [scale(0, 3, { log: true }), scale(0, 100)]
  const [piece] = curvedPieces([[1, 0], [1000, 100], [1000, 0]], scales)
  assert.deepEqual(piece[0], [0, 0])
  let checked = 0
  for (const [x, y] of piece) {
    const value = 10 ** ((x / 1000) * 3)
    const up = y / 10
    // Each point is on one of the three sides, in the units of the data.
    const off = Math.min(Math.abs(up - (100 * (value - 1)) / 999), Math.abs(value - 1000) / 10, Math.abs(up))
    assert.ok(off < 1e-6, `${value}, ${up}`)
    checked++
  }
  assert.ok(checked > 20)
  // The straight lines between the points stay within a pixel or so of the curve.
  const top = piece.slice(0, piece.findIndex(([x, y]) => x > 999.9 && y > 999.9) + 1)
  for (let i = 1; i < top.length; i++) {
    const [x, y] = [(top[i - 1][0] + top[i][0]) / 2, (top[i - 1][1] + top[i][1]) / 2]
    const curve = (1000 * (10 ** (0.003 * x) - 1)) / 999
    const slope = (top[i][1] - top[i - 1][1]) / (top[i][0] - top[i - 1][0])
    assert.ok(Math.abs(curve - y) / Math.hypot(1, slope) < 0.5, `${x}, ${y}`)
  }
  // What is at zero or less has no place, so the outline is open there, beyond the edge of the plot.
  const open = curvedPieces([[-10, 10], [100, 10], [100, 90], [-10, 90]], scales)
  assert.equal(open.length, 1)
  const [first, last] = [open[0][0], open[0].at(-1)]
  for (const [[x, y], height] of [[first, 100], [last, 900]]) {
    near(x, -1000, 1e-6)
    near(y, height, 1e-6)
  }
  assert.ok(open[0].some(([x, y]) => Math.abs(x - 2000 / 3) < 1e-6 && Math.abs(y - 500) < 400.001))
  // One that crosses zero twice is in two pieces.
  assert.equal(curvedPieces([[-5, 0], [50, 20], [-5, 40], [50, 60]], scales).length, 2)
  assert.deepEqual(curvedPieces([[-5, 0], [-1, 20], [0, 40]], scales), [])
})

test('colours follow the values', () => {
  const colours = (values, limits, log = false, reverse = false) => {
    const found = colourByValue(column(...values), 'Autumn', limits, log, reverse, 200)
    return values.map((_, i) => [...found.slice(4 * i, 4 * i + 4)])
  }
  // Autumn goes from red to yellow, so only green changes.
  assert.deepEqual(colours([0, 50, 100, -9, 999, NaN], [0, 100]), [
    [255, 0, 0, 200], [255, 128, 0, 200], [255, 255, 0, 200], [255, 0, 0, 200], [255, 255, 0, 200], [170, 170, 170, 200],
  ])
  assert.deepEqual(colours([0, 100], [0, 100], false, true), [[255, 255, 0, 200], [255, 0, 0, 200]])
  assert.deepEqual(colours([1, 10, 100, -5], [1, 100], true).map((c) => c[1]), [0, 128, 255, 170])
})

test('colours between two stops are a mix of both', () => {
  const [map, steps] = [COLOUR_MAPS.Viridis, 255]
  const values = Float32Array.from({ length: steps + 1 }, (_, i) => i)
  const found = colourByValue(values, 'Viridis', [0, steps], false, false, 255)
  const part = (stop, c) => Number.parseInt(map[stop].slice(1 + 2 * c, 3 + 2 * c), 16)
  for (let i = 0; i <= steps; i++) {
    const at = (i / steps) * (map.length - 1)
    for (const c of [0, 1, 2]) {
      const mixed = part(Math.floor(at), c) * (1 - (at % 1)) + part(Math.ceil(at), c) * (at % 1)
      near(found[4 * i + c], mixed, 1)
    }
  }
})

test('regions have their own colours', () => {
  const model = { colours: ['#ff0000', '#00ff80'] }
  const found = [...colourByRegion(column(2, 0, 1, 9), model, 200, '#102030')]
  assert.deepEqual(found, [0, 255, 128, 200, 16, 32, 48, 100, 255, 0, 0, 200, 16, 32, 48, 200])
})

test('every series has a colour of its own', () => {
  const colours = Array.from({ length: 160 }, (_, i) => seriesColour(i))
  assert.ok(colours.every((c) => /^#[0-9a-f]{6}$/.test(c)))
  assert.equal(new Set(colours).size, 160)
  assert.ok(Object.values(COLOUR_MAPS).flat().every((c) => /^#[0-9a-f]{6}$/.test(c)))
})

test('histograms count every value once', () => {
  // Each bar holds its start but not its end, apart from the last.
  assert.deepEqual([...countAlong(scale(0, 3), column(0, 0.5, 1, 2, 2.9, 3, 3.1, -1, NaN), 3)], [2, 1, 3])
  assert.deepEqual([...countAlong(scale(0, 3, { reverse: true }), column(0, 0.5, 1), 3)], [0, 1, 2])
  assert.deepEqual([...countAlong(scale(0, 2, { log: true }), column(1, 9, 10, 100, 0), 2)], [2, 2])
  const random = randomFrom(3)
  for (let i = 0; i < 300; i++) {
    const [step, bars] = [[0.1, 1 / 3, 0.7, 5][i % 4], 2 + Math.floor(random() * 50)]
    // Values on the edges themselves are the hard ones.
    const values = Float32Array.from({ length: 200 }, () => Math.floor(random() * (bars + 1)) * step)
    const expected = new Array(bars).fill(0)
    for (const v of values) expected[Math.min(Math.round(v / step), bars - 1)]++
    assert.deepEqual([...countAlong(scale(0, bars * step), values, bars)], expected, `${bars} bars of ${step}`)
  }
})

test('cells in several series are counted once', () => {
  const isNew = unseenRows([
    { sample: 0, rows: Uint32Array.of(1, 5) }, { sample: 0, rows: Uint32Array.of(5, 9) }, { sample: 1, rows: Uint32Array.of(5) },
  ])
  assert.deepEqual([[0, 5], [0, 5], [0, 9], [1, 5], [1, 5], [0, 1]].map(([s, r]) => isNew(s, r)), [true, false, true, true, false, true])
})

test('averages follow the values, and are blank where there are none', () => {
  const across = Float32Array.from({ length: 5000 }, (_, i) => i / 50) // 0 to 100
  const values = across.map((x) => (x < 60 ? 2 * x + 1 : NaN))
  const found = averageAlong(scale(0, 100), across, values, 0.01)
  for (const at of [20, 60, 100]) near(found[at], 2 * ((at + 0.5) / 2) + 1, 0.05)
  assert.ok(found.slice(130).every(Number.isNaN))
  const flipped = averageAlong(scale(0, 100, { reverse: true }), across, values, 0.01)
  assert.deepEqual([...flipped].reverse(), [...found])
  // One step up is smoothed into a slope, half way up in the middle.
  const step = averageAlong(scale(0, 100), across, across.map((x) => (x < 50 ? 0 : 10)), 0.05)
  near(step[99] + step[100], 10, 0.05)
  assert.ok(step[60] < 0.1 && step[140] > 9.9)
})

test('averages are weighted by how near the points are', () => {
  const random = randomFrom(4)
  const across = Float32Array.from({ length: 60 }, () => 10 + 20 * random())
  const values = across.map(() => random())
  for (const width of [0.02, 0.1]) {
    const found = averageAlong(scale(10, 30), across, values, width)
    const spread = width * 200
    found.forEach((average, at) => {
      let [sum, total, close] = [0, 0, false]
      across.forEach((x, i) => {
        const away = Math.floor((x - 10) * 10) - at
        if (Math.abs(away) > 3 * spread) return
        const weight = Math.exp(-(away ** 2) / (2 * spread ** 2))
        sum += weight * values[i]
        total += weight
        close ||= Math.abs(away) <= spread
      })
      if (close) near(average, sum / total, 1e-5)
      else assert.ok(Number.isNaN(average))
    })
  }
})
