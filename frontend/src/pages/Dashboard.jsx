import { useState } from 'react';
import { Link } from 'react-router-dom';
import dicomParser from 'dicom-parser';
import Viewer from '../components/Viewer';
import { analyse } from '../lib/api';
import { makeReport } from '../lib/report';

export default function Dashboard() {
  const [scans, setScans] = useState([null, null]);
  const [errors, setErrors] = useState(['', '']);
  const [patient, setPatient] = useState('');
  const [same, setSame] = useState(false);
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState('');
  const [result, setResult] = useState(null);

  const put = (i, scan, error = '') => {
    setScans(s => s.map((x, j) => j === i ? scan : x));
    setErrors(e => e.map((x, j) => j === i ? error : x));
    setResult(null); setNote(''); setSame(false);
  };
  async function load(i, files) {
    if (!files.length) return;
    if (files.length > 1) return put(i, null, 'Add one file per card.');
    const file = files[0], dicom = /\.dcm$/i.test(file.name);
    if (!dicom && !['image/png','image/jpeg'].includes(file.type)) return put(i, null, 'Use a PNG, JPG or DICOM (.dcm) file.');
    if (file.size > 50e6) return put(i, null, 'File must be under 50 MB.');
    const scan = { file, dicom, id: `v${i}-${Date.now()}` };
    try {
      if (dicom) {
        const d = dicomParser.parseDicom(new Uint8Array(await file.arrayBuffer()));
        scan.modality = d.string('x00080060'); scan.pid = d.string('x00100020');
      } else { scan.url = URL.createObjectURL(file); await new Promise((ok, no) => { const im = new Image(); im.onload = ok; im.onerror = no; im.src = scan.url; }); }
      put(i, scan);
    } catch { put(i, null, 'This file is damaged or unreadable.'); }
  }
  const list = scans[0] ? scans.filter(Boolean) : [];
  const mismatch = list.length === 2 && list[0].pid && list[1].pid && list[0].pid !== list[1].pid;
  const blocked = !scans[0] || (scans[1] && (!same || mismatch));
  async function run() {
    setBusy(true); setNote(''); setResult(null);
    try { setResult(await analyse(list, patient)); } catch (e) { setNote(e.message); }
    setBusy(false);
  }
  const R = result?.scans || [];
  const each = fn => list.map((s, i) => <p key={s.id}><b className="text-navy">Scan 0{i+1}: </b>{fn(R[i]) || 'Awaiting model output.'}</p>);
  const findings = r => r?.findings?.map(f => f.label).join(', ');

  return <main className="wrap space-y-8">
    <section>
      <h2>Upload & analyse medical scans</h2>
      <label className="block mb-4 text-sm font-semibold">Patient identifier (optional)
        <input value={patient} onChange={e => setPatient(e.target.value)} className="block mt-1 rounded-lg border border-slate-300 px-3 py-2" /></label>
      <fieldset disabled={busy} className="grid gap-4 md:grid-cols-2">
        {scans.map((s, i) => <div key={i} className="card" data-scan={i} onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); if (!busy) load(i, e.dataTransfer.files); }}>
          <h3>Scan 0{i+1} {i ? '(optional)' : '(required)'}</h3>
          {s ? <><Viewer scan={s} />
              <div className="flex justify-between gap-2 mt-2 text-sm"><span className="truncate">✓ Ready: {s.file.name}{s.modality && ` (${s.modality})`}</span><button onClick={() => put(i, null)} className="text-red-700 font-semibold">Remove</button></div></>
            : <label className="mt-2 h-64 grid place-content-center text-center rounded-xl border-2 border-dashed border-teal/50 bg-mist cursor-pointer focus-within:ring-2">
              <span className="font-semibold text-teal">Upload image</span><span className="text-sm">or drag and drop PNG, JPG or DICOM</span>
              <input type="file" accept=".png,.jpg,.jpeg,.dcm" className="sr-only" onChange={e => { load(i, e.target.files); e.target.value = ''; }} /></label>}
          {errors[i] && <p role="alert" className="text-red-700 text-sm mt-2">{errors[i]}</p>}
        </div>)}
      </fieldset>
      {scans[1] && <label className="block mt-3"><input type="checkbox" checked={same} onChange={e => setSame(e.target.checked)} /> I confirm both scans belong to the same patient</label>}
      {mismatch && <p role="alert" className="text-red-700">The DICOM patient IDs do not match.</p>}
      {!scans[0] && scans[1] && <p role="alert" className="text-red-700">Add Scan 01 to continue.</p>}
      <button className="btn mt-4" disabled={blocked || busy} onClick={run}>{busy ? 'Analysing…' : 'Run analysis'}</button>
      {note && <p role="status" className="mt-3 rounded-xl bg-amber-50 p-3 text-amber-800">{note}</p>}
    </section>

    <section><h2>Visual AI explanation: Grad-CAM</h2>
      <div className="grid gap-4 md:grid-cols-2">{[0, 1].filter(i => i === 0 || list[1]).map(i => <div key={i} className="card">
        <h3>Scan 0{i+1}</h3>
        {R[i]?.gradcam ? <div className="grid grid-cols-2 gap-2">{list[i].url && <img src={list[i].url} alt="Original" />}<img src={R[i].gradcam} alt="Grad-CAM overlay" /></div>
          : <p>No heatmap yet. It appears here only when a trained model generates it from your scan. Compare it with the original in the viewer above.</p>}
      </div>)}</div>
    </section>

    <section><h2>Understanding the AI prediction</h2>
      <div className="grid gap-4 md:grid-cols-2">
        {[['What did the AI detect?', findings], ['Where is the evidence?', r => r?.where], ['Why did the AI make this prediction?', r => r?.why],
          ['Confidence and uncertainty', r => r?.findings && `${r.findings.map(f => `${f.label}: ${Math.round(f.confidence*100)}%`).join(', ')}. ${r.uncertain ? 'Uncertain: refer for review.' : 'Clinician review still required.'}`]]
          .map(([t, fn]) => <div key={t} className="card"><h3>{t}</h3>{list.length ? each(fn) : <p>Upload a scan to begin.</p>}</div>)}
      </div>
      <p className="text-sm mt-2">Model explanations are not confirmed medical causes.</p>
    </section>

    <section><h2>Patient-level analysis</h2><div className="card">
      {list.length === 2 ? <>{each(findings)}<p className="mt-2">{result?.fusion || 'Fusion model not connected. No combined result has been produced.'}</p></>
        : <p>{list.length ? 'One scan uploaded: individual analysis only, with no fusion.' : 'Upload two scans of one patient to use fusion.'}</p>}
    </div></section>

    <div className="flex flex-wrap gap-3">
      <button className="btn" disabled={blocked || busy} onClick={() => makeReport(list, patient, result)}>Generate PDF report</button>
      <Link to="/" className="btn">Back to Home</Link>
    </div>
  </main>;
}
