// Drive a running CytoMAP in Chrome: node e2e/smoke.mjs LAUNCH_URL [SCREENSHOT]
import assert from 'node:assert/strict'
import { chromium } from 'playwright'

const [url, screenshot] = process.argv.slice(2)
const browser = await chromium.launch({ channel: 'chrome', args: ['--use-angle=default'] })
try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 } })
  const problems = []
  page.on('pageerror', (error) => problems.push(error.message))
  page.on('console', (entry) => entry.type() === 'error' && problems.push(entry.text()))

  const started = Date.now()
  await page.goto(url)
  await page.locator('canvas').first().waitFor()
  await page.waitForTimeout(1500)
  console.log('renderer:', await page.evaluate(() => {
    const gl = document.createElement('canvas').getContext('webgl2')
    const info = gl.getExtension('WEBGL_debug_renderer_info')
    return gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER)
  }))
  console.log(`ready within ${Date.now() - started} ms (includes a 1500 ms settle)`)

  // Frame times while panning.
  await page.evaluate(() => {
    window.frames = []
    let last = performance.now()
    const tick = (now) => { window.frames.push(now - last); last = now; requestAnimationFrame(tick) }
    requestAnimationFrame(tick)
  })
  await page.mouse.move(780, 400)
  await page.mouse.down()
  for (let i = 0; i < 120; i++) await page.mouse.move(780 + 80 * Math.sin(i / 10), 400 + i / 4)
  await page.mouse.move(780, 400)
  await page.mouse.up()
  const frames = (await page.evaluate(() => window.frames)).sort((a, b) => a - b)
  const at = (q) => frames[Math.floor(q * (frames.length - 1))].toFixed(1)
  console.log(`pan: ${frames.length} frames, median ${at(0.5)} ms, p95 ${at(0.95)} ms`)

  await page.getByRole('button', { name: 'Draw gate' }).click()
  for (const [x, y] of [[620, 250], [900, 270], [920, 560], [640, 540]]) {
    await page.mouse.click(x, y)
    await page.waitForTimeout(350)
  }
  const gateStarted = Date.now()
  await page.getByRole('button', { name: 'Finish gate' }).click()
  const status = page.getByRole('status')
  await status.waitFor()
  console.log(`gate: ${await status.innerText()} in ${Date.now() - gateStarted} ms`)
  assert.ok(Number((await status.innerText()).split(' ')[0].replaceAll(',', '')) > 0)
  await page.waitForTimeout(500)
  if (screenshot) await page.screenshot({ path: screenshot })
  assert.deepEqual(problems, [])
} finally {
  await browser.close()
}
