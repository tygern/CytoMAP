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
export function ImagePanel({ layer, onChange, onError }: {
  layer: ImageLayer | null
  onChange: (layer: ImageLayer | null) => void
  onError: (message: string | null) => void
}) {
  const [path, setPath] = useState<string | null>(null)
  const [browsing, setBrowsing] = useState(false)
  const [channels, setChannels] = useState<(ImageDetails['channels'][number] & { shown: boolean })[]>([])
  const [extent, setExtent] = useState<ImageLayer['extent']>([0, 0, 1, 1])
  const [opacity, setOpacity] = useState(1)
  const [url, setUrl] = useState<string | null>(null)

  const shown = channels.flatMap((c, index) =>
    (c.shown ? [{ index, colour: c.colour, low: c.low, high: c.high }] : []))
  const request = JSON.stringify([path, shown])
  useEffect(() => {
    if (!path || !shown.length) {
      setUrl(null)
      return
    }
    let current = true
    // Wait until the settings stop changing, since large images take a moment.
    const timer = setTimeout(() => {
      fetchImage({ path, channels: shown }).then(
        (made) => (current ? setUrl(made) : URL.revokeObjectURL(made)),
        (reason) => current && onError(describeError(reason)),
      )
    }, 300)
    return () => { current = false; clearTimeout(timer) }
  }, [request]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => () => { if (url) URL.revokeObjectURL(url) }, [url])
  useEffect(() => {
    onChange(url ? { url, extent, opacity } : null)
  }, [url, extent, opacity]) // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div>
      <div className="buttons">
        <button onClick={() => setBrowsing(true)}>{path ? 'Change…' : 'Choose an image…'}</button>
        {path && <button onClick={() => { setPath(null); setChannels([]) }}>Remove</button>}
      </div>
      {path && !layer && shown.length > 0 && <p className="hint">Preparing the image…</p>}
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
