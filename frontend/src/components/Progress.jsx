import { useEffect, useState } from 'react';

// Full-screen "analysis in progress" panel: the steps of the run, the current one spinning, and elapsed time.
// steps: [label], current: index of the step running now.
export default function Progress({ steps, current }) {
  const [start] = useState(() => Date.now());
  const [now, setNow] = useState(Date.now());
  useEffect(() => { const t = setInterval(() => setNow(Date.now()), 500); return () => clearInterval(t); }, []);
  const seconds = Math.floor((now - start) / 1000);
  return <div className="fixed inset-0 z-50 grid place-items-center bg-navy/40 backdrop-blur-sm p-4" role="dialog" aria-modal="true" aria-labelledby="progress-title">
    <div className="card w-full max-w-md shadow-xl">
      <div className="flex items-center gap-3">
        <span className="h-9 w-9 shrink-0 rounded-full border-4 border-sky border-t-teal animate-spin" aria-hidden="true" />
        <div><h3 id="progress-title" className="m-0">Analysis in progress</h3>
          <p className="text-sm m-0" aria-live="polite">{steps[current]} · {seconds}s</p></div>
      </div>
      <ol className="mt-4 space-y-2 text-sm">
        {steps.map((s, i) => <li key={s} className={`flex items-center gap-2 ${i > current ? 'opacity-50' : ''}`}>
          <span className={`grid h-5 w-5 shrink-0 place-items-center rounded-full text-xs font-bold ${i < current ? 'bg-teal text-white' : i === current ? 'border-2 border-teal text-teal' : 'border-2 border-slate-300'}`}>{i < current ? '✓' : i + 1}</span>
          <span className={i === current ? 'font-semibold text-navy' : ''}>{s}</span>
        </li>)}
      </ol>
      <div className="mt-4 h-1.5 rounded-full bg-sky overflow-hidden"><div className="h-full bg-teal transition-all duration-500" style={{ width: `${Math.round(100 * (current + 0.5) / steps.length)}%` }} /></div>
      <p className="text-xs mt-3 mb-0">The models run on this computer's processor; a run usually takes 10-60 seconds.</p>
    </div>
  </div>;
}
