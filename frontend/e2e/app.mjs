// Start CytoMAP and open it in Chrome.
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { mkdtemp, readFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright'

const backend = fileURLToPath(new URL('../../backend', import.meta.url))

/** Set CYTOMAP_SLOW to 6, say, to act like a computer six times slower with no graphics card. */
const slow = Number(process.env.CYTOMAP_SLOW ?? 0)

/** Stop a program once this test ends, even if the test is killed. That closes the pipe, which the helper waits for. */
function stopWithTest(pid) {
  const helper = spawn(process.execPath, ['-e', `process.stdin.resume().on('close', () => { try { process.kill(${pid}) } catch {} })`], {
    stdio: ['pipe', 'ignore', 'ignore'], detached: true,
  })
  helper.unref()
  helper.stdin.unref()
}

/** Set CYTOMAP_APP to test a packaged app instead of the source. */
async function start(args) {
  const [command, ...before] = process.env.CYTOMAP_APP
    ? [process.env.CYTOMAP_APP]
    : ['uv', 'run', '--project', backend, 'cytomap']
  const folder = await mkdtemp(join(tmpdir(), 'cytomap-start-'))
  const file = join(folder, 'url')
  const app = spawn(command, [...before, ...args, '--no-browser', '--url-file', file], {
    stdio: ['ignore', 'ignore', 'inherit'],
  })
  if (app.pid) stopWithTest(app.pid)
  let stopped = null
  app.on('error', (error) => { stopped = error })
  app.on('exit', (code) => { stopped = new Error(`CytoMAP stopped with code ${code}`) })
  try {
    for (let waited = 0; waited < 90_000; waited += 100) {
      if (stopped) throw stopped
      const url = await readFile(file, 'utf8').catch(() => null)
      if (url) return { app, url }
      await new Promise((resolve) => setTimeout(resolve, 100))
    }
    app.kill()
    throw new Error('CytoMAP did not start')
  } finally {
    await rm(folder, { recursive: true, force: true })
  }
}

// GitHub's Windows computers have no graphics card, so ask Chrome to draw in software there.
const software = slow || (process.env.CI && process.platform === 'win32')

/** Without `graphics`, act like a browser that cannot draw plots. Problems matching `expected` are allowed.
 * `screen` changes the size of the window or how sharp it is. */
export async function withApp(args, test, { graphics = true, expected = graphics ? null : /WebGL/, screen = {} } = {}) {
  const { app, url } = await start(args)
  let browser, page
  const problems = []
  const started = Date.now()
  try {
    browser = await chromium.launch({
      channel: 'chrome', args: software ? ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] : ['--use-angle=default'],
    })
    page = await (await browser.newContext({ viewport: { width: 1400, height: 850 }, ...screen })).newPage()
    page.setDefaultTimeout(8_000)
    // Allow a single WebGL drawing, since browsers discard the oldest once there are too many.
    await page.addInitScript((allowed) => {
      let first = null
      for (const Canvas of [HTMLCanvasElement, OffscreenCanvas]) {
        const original = Canvas.prototype.getContext
        Canvas.prototype.getContext = function (kind, ...rest) {
          if (!/webgl/.test(kind)) return original.call(this, kind, ...rest)
          first ??= this
          return allowed && first === this ? original.call(this, kind, ...rest) : null
        }
      }
    }, graphics)
    page.on('pageerror', (error) => problems.push(error.message))
    page.on('console', (entry) => entry.type() === 'error' && problems.push(entry.text()))
    if (slow) {
      const session = await page.context().newCDPSession(page)
      await session.send('Emulation.setCPUThrottlingRate', { rate: slow })
    }
    await page.goto(url)
    await test(page, url)
    assert.deepEqual(problems.filter((p) => !expected?.test(p)), [])
  } catch (error) {
    console.log(`Failed after ${Date.now() - started} ms. Problems on the page:`, problems)
    const folder = process.env.CYTOMAP_FAILURES
    if (page && folder) await page.screenshot({ path: join(folder, 'failure.png') }).catch(console.log)
    throw error
  } finally {
    await browser?.close()
    app.kill()
  }
}

/** Outline the middle of the plot and return how many cells it holds. */
export async function outlineCells(page) {
  const box = await page.locator('.pane:visible .canvas').boundingBox()
  await page.getByRole('button', { name: 'Draw outline', exact: true }).click()
  for (const [x, y] of [[0.3, 0.3], [0.7, 0.32], [0.72, 0.7], [0.32, 0.68]]) {
    await page.mouse.click(box.x + x * box.width, box.y + y * box.height)
  }
  await page.getByRole('button', { name: 'Finish outline' }).click()
  const status = page.getByRole('status').filter({ hasText: '%' })
  await status.waitFor()
  return Number((await status.innerText()).split(' ')[0].replaceAll(',', ''))
}
