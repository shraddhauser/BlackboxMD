// Small optional card for a lung ultrasound clip. There is no ultrasound model yet: the clip is checked here,
// stored by the backend with the patient's studies and listed in the report as "in development".
export const US_LIMITS = { maxBytes: 100e6, minSeconds: 3, maxSeconds: 60, minWidth: 480, minHeight: 360 };
export const US_RULES = [
  'Format: MP4 (H.264) or WebM, under 100 MB',
  'Length: 3 to 60 seconds, one probe position per clip',
  'Resolution: at least 480 x 360 (640 x 480 or more recommended)',
  'Frame rate: 15 frames per second or more recommended',
  'B-mode lung ultrasound, without measurements or text drawn over the image',
  'Anonymised: no names, IDs or dates burned into the video',
];

function readMeta(url) {
  return new Promise((ok, no) => {
    const v = document.createElement('video');
    v.preload = 'metadata'; v.muted = true;
    v.onloadedmetadata = () => ok({ duration: v.duration, width: v.videoWidth, height: v.videoHeight });
    v.onerror = () => no(new Error('unreadable'));
    v.src = url;
  });
}

export async function checkClip(file) {
  if (!/\.(mp4|webm)$/i.test(file.name)) throw new Error('Use an MP4 or WebM clip.');
  if (file.size > US_LIMITS.maxBytes) throw new Error('The clip must be under 100 MB.');
  const url = URL.createObjectURL(file);
  let meta;
  try { meta = await readMeta(url); }
  catch { URL.revokeObjectURL(url); throw new Error('This clip cannot be read by the browser.'); }
  const problems = [];
  const { minSeconds, maxSeconds, minWidth, minHeight } = US_LIMITS;
  if (!Number.isFinite(meta.duration) || meta.duration < minSeconds || meta.duration > maxSeconds)
    problems.push(`length ${Number.isFinite(meta.duration) ? meta.duration.toFixed(1) + ' s' : 'unknown'} (needs ${minSeconds}-${maxSeconds} s)`);
  if (meta.width < minWidth || meta.height < minHeight)
    problems.push(`resolution ${meta.width} x ${meta.height} (needs at least ${minWidth} x ${minHeight})`);
  if (problems.length) { URL.revokeObjectURL(url); throw new Error(`Clip not accepted: ${problems.join('; ')}.`); }
  return { file, url, ...meta };
}

export default function Ultrasound({ clip, error, onPick, onRemove }) {
  return <div className="card mt-4" data-ultrasound>
    <div className="flex flex-wrap items-center gap-2 mb-2"><h3 className="mb-0">Lung ultrasound clip (optional)</h3><span className="tag">In development</span></div>
    {clip ? <div className="grid gap-4 md:grid-cols-[16rem_1fr] items-start">
        <video src={clip.url} controls muted className="w-full h-40 bg-black rounded-xl" />
        <div className="text-sm space-y-1">
          <p><b className="text-navy">Ready:</b> {clip.file.name}</p>
          <p>{clip.duration.toFixed(1)} s, {clip.width} x {clip.height}, {(clip.file.size / 1e6).toFixed(1)} MB</p>
          <p className="rounded-xl bg-amber-50 p-2 text-amber-800">Not analysed: the ultrasound model is in development. The clip is stored with this patient's studies and listed in the report.</p>
          <button onClick={onRemove} className="text-red-700 font-semibold">Remove</button>
        </div>
      </div>
      : <div className="grid gap-4 md:grid-cols-[16rem_1fr] items-start">
        <label className="h-24 grid place-content-center text-center rounded-xl border-2 border-dashed border-teal/50 bg-mist cursor-pointer focus-within:ring-2">
          <span className="font-semibold text-teal">Upload clip</span><span className="text-sm">MP4 or WebM</span>
          <input type="file" accept=".mp4,.webm,video/mp4,video/webm" className="sr-only" onChange={e => { onPick(e.target.files); e.target.value = ''; }} />
        </label>
        <ul className="text-sm list-disc pl-5 space-y-0.5">{US_RULES.map(r => <li key={r}>{r}</li>)}</ul>
      </div>}
    {error && <p role="alert" className="text-red-700 text-sm mt-2">{error}</p>}
  </div>;
}
