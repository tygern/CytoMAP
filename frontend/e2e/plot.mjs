// Pan and outline many cells: node e2e/plot.mjs [CELLS] [SCREENSHOT]
import assert from 'node:assert/strict'
import { outlineCells, withApp } from './app.mjs'

const [cells = '1000000', screenshot] = process.argv.slice(2)

await withApp(['--demo', cells], async (page) => {
  await page.locator('canvas').first().waitFor()
  await page.waitForTimeout(1000)
  await page.evaluate(() => {
    window.frames = []
    let last = performance.now()
    const tick = (now) => { window.frames.push(now - last); last = now; requestAnimationFrame(tick) }
    requestAnimationFrame(tick)
  })
  await page.mouse.move(900, 400)
  await page.mouse.down()
  for (let i = 0; i < 120; i++) await page.mouse.move(900 + 80 * Math.sin(i / 10), 400 + i / 4)
  await page.mouse.move(900, 400)
  await page.mouse.up()
  const frames = (await page.evaluate(() => window.frames)).sort((a, b) => a - b)
  const at = (q) => frames[Math.floor(q * (frames.length - 1))].toFixed(1)
  console.log(`pan: median ${at(0.5)} ms, p95 ${at(0.95)} ms per frame`)

  const inside = await outlineCells(page)
  console.log(`outlined ${inside.toLocaleString()} cells`)
  assert.ok(inside > 0 && inside < Number(cells))
  if (screenshot) await page.screenshot({ path: screenshot })
})
