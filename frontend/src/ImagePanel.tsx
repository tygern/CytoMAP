import { useEffect, useState } from 'react'
import { describeError, fetchImage, inspectImage, type ImageDetails } from './api'
import { FileBrowser } from './FileBrowser'
import { NumberInput } from './widgets'

export interface ImageLayer {
  url: string
  extent: [number, number, number, number]
  opacity: number
}

/** Choose a microscope image to show behind the cells, and how its channels look. */
export function ImagePanel({ onChange, onWaiting }: {
  onChange: (layer: ImageLayer | null) => void
  /** Whether a different picture is on its way. */
  onWaiting: (waiting: boolean) => void
}) {
  const [path, setPath] = useState<string | null>(null)
  const [browsing, setBrowsing] = useState(false)
  const [channels, setChannels] = useState<(ImageDetails['channels'][number] & { shown: boolean })[]>([])
  const [extent, setExtent] = useState<ImageLayer['extent']>([0, 0, 1, 1])
  const [opacity, setOpacity] = useState(1)
  /** The last picture that arrived, and which file it is of. */
  const [made, setMade] = useState<{ url: string; path: string; request: string } | null>(null)
  const [failure, setFailure] = useState<{ request: string; message: string } | null>(null)
  const [attempt, setAttempt] = useState(0)

  const shown = channels.flatMap((c, index) =>
    (c.shown ? [{ index, colour: c.colour, low: c.low, high: c.high }] : []))
  const request = JSON.stringify([path, shown])
  useEffect(() => {
    if (!path || !shown.length) {
      setMade(null)
      return
    }
    setFailure(null)
    let current = true
    // Wait until the settings stop changing, since large images take a moment.
    const timer = setTimeout(() => {
      fetchImage({ path, channels: shown }).then(
        (url) => (current ? setMade({ url, path, request }) : URL.revokeObjectURL(url)),
        (reason) => {
          if (!current) return
          // The old picture no longer matches the settings beside it.
          setMade(null)
          setFailure({ request, message: describeError(reason) })
        },
      )
    }, 300)
    return () => { current = false; clearTimeout(timer) }
  }, [request, attempt]) // eslint-disable-line react-hooks/exhaustive-deps

  const url = made?.url
  useEffect(() => () => { if (url) URL.revokeObjectURL(url) }, [url])
  // Another file has its own size, so never stretch the last one to fit it.
  const ours = made !== null && made.path === path
  useEffect(() => {
    onChange(ours ? { url: made.url, extent, opacity } : null)
  }, [ours, made, extent, opacity]) // eslint-disable-line react-hooks/exhaustive-deps
  const failed = failure?.request === request ? failure.message : null
  const waiting = path !== null && shown.length > 0 && made?.request !== request && !failed
  useEffect(() => { onWaiting(waiting) }, [waiting]) // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div>
      <div className="buttons">
        <button onClick={() => setBrowsing(true)}>{path ? 'Change…' : 'Choose an image…'}</button>
        {path && <button onClick={() => { setPath(null); setChannels([]) }}>Remove</button>}
      </div>
      {waiting && <p className="hint">Preparing the image…</p>}
      {failed && (
        <p role="alert">
          The image cannot be shown. {failed} <button onClick={() => setAttempt((n) => n + 1)}>Try again</button>
        </p>
      )}
      {channels.map((channel, i) => {
        const change = (next: Partial<typeof channel>) =>
          setChannels((all) => all.map((c, j) => (j === i ? { ...c, ...next } : c)))
        return (
          <div key={i} className="series">
            <input type="checkbox" aria-label={`Show ${channel.name}`} checked={channel.shown} onChange={(e) => change({ shown: e.target.checked })} />
            <input type="color" aria-label={`Colour of ${channel.name}`} value={channel.colour} onChange={(e) => change({ colour: e.target.value })} />
            <span>{channel.name}</span>
            <NumberInput label={`${channel.name} darkest`} value={channel.low} onChange={(v) => v !== null && change({ low: v })} />
            <NumberInput label={`${channel.name} brightest`} value={channel.high} onChange={(v) => v !== null && change({ high: v })} />
          </div>
        )
      })}
      {path && (
        <>
          <label>Opacity<input type="range" min={0} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(Number(e.target.value))} /></label>
          <p className="hint">
            Position in the units of the cells. If the image is upside down, swap Bottom and Top, or tick Flip
            beside Vertical under Scales to turn the whole plot over.
          </p>
          <div className="extent">
            {['Left', 'Bottom', 'Right', 'Top'].map((name, i) => (
              <label key={name}>
                {name}
                <NumberInput
                  label={`${name} edge of the image`} value={extent[i]}
                  onChange={(v) => v !== null && setExtent((all) => all.map((e, j) => (j === i ? v : e)) as ImageLayer['extent'])}
                />
              </label>
            ))}
          </div>
        </>
      )}
      {browsing && (
        <FileBrowser
          mode="image" onClose={() => setBrowsing(false)}
          onOpen={async (entry) => {
            const found = await inspectImage(entry.path)
            setChannels(found.channels.map((c, i) => ({ ...c, shown: i < 3 })))
            setExtent(found.extent)
            setPath(entry.path)
            setBrowsing(false)
          }}
        />
      )}
    </div>
  )
}
