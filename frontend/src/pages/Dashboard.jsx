import { useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import dicomParser from 'dicom-parser';
import Viewer from '../components/Viewer';
import Ultrasound, { checkClip } from '../components/Ultrasound';
import Progress from '../components/Progress';
import { MODALITIES, PATIENT_RE, analysePatient, section, uploadStudy } from '../lib/api';
import { makeReport } from '../lib/report';

const DICOM_MODALITY = { CT: 'CT', CR: 'XRAY', DX: 'XRAY', DR: 'XRAY', MR: 'MRI' };
const dicomDate = d => /^\d{8}$/.test(d || '') ? `${d.slice(0, 4)}-${d.slice(4, 6)}-${d.slice(6)}` : '';
const today = () => new Date().toISOString().slice(0, 10);
const newRef = () => `anon-${Date.now().toString(36)}`;

export default function Dashboard() {
  const [scans, setScans] = useState([null, null]);
  const [errors, setErrors] = useState(['', '']);
  const [patient, setPatient] = useState('');
  const [same, setSame] = useState(false);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState(null); // {steps, current} while a run is going
  const [note, setNote] = useState('');
  const [result, setResult] = useState(null);
  const [clip, setClip] = useState(null);
  const [clipError, setClipError] = useState('');
  const uploaded = useRef({}); // upload key -> study_id, so re-running does not upload the same scan twice

  const reset = () => { setResult(null); setNote(''); };
  const put = (i, scan, error = '') => {
    setScans(s => s.map((x, j) => j === i ? scan : x));
    setErrors(e => e.map((x, j) => j === i ? error : x));
    reset(); setSame(false);
  };
  const edit = (i, patch) => { setScans(s => s.map((x, j) => j === i ? { ...x, ...patch } : x)); reset(); };
  async function load(i, files) {
    if (!files.length) return;
    if (files.length > 1) return put(i, null, 'Add one file per card.');
    const file = files[0], name = file.name.toLowerCase();
    const dicom = name.endsWith('.dcm'), nifti = /\.nii(\.gz)?$/.test(name);
    if (!dicom && !nifti && !['image/png', 'image/jpeg'].includes(file.type)) return put(i, null, 'Use a PNG, JPG or DICOM (.dcm) file, or a NIfTI volume (.nii, .nii.gz) for MRI.');
    if (file.size > 50e6) return put(i, null, 'File must be under 50 MB.');
    if (!dicom && !nifti && file.size > 10e6) return put(i, null, 'PNG and JPG images must be under 10 MB.');
    const scan = { file, dicom, nifti, id: `v${i}-${Date.now()}`, modality: nifti ? 'MRI' : '', date: '' };
    try {
      if (dicom) {
        const d = dicomParser.parseDicom(new Uint8Array(await file.arrayBuffer()));
        scan.dicomModality = d.string('x00080060'); scan.pid = d.string('x00100020');
        scan.modality = DICOM_MODALITY[scan.dicomModality] || '';
        scan.date = dicomDate(d.string('x00080020'));
      } else if (!nifti) { scan.url = URL.createObjectURL(file); await new Promise((ok, no) => { const im = new Image(); im.onload = ok; im.onerror = no; im.src = scan.url; }); }
      put(i, scan);
    } catch { put(i, null, 'This file is damaged or unreadable.'); }
  }
  async function pickClip(files) {
    if (!files?.length) return;
    try { setClip(await checkClip(files[0])); setClipError(''); }
    catch (e) { setClip(null); setClipError(e.message); }
    reset();
  }

  const list = scans[0] ? scans.filter(Boolean) : [];
  const mismatch = list.length === 2 && list[0].pid && list[1].pid && list[0].pid !== list[1].pid;
  const badPatient = patient !== '' && !PATIENT_RE.test(patient);
  const noModality = list.some(s => !s.modality);
  const blocked = !scans[0] || (scans[1] && (!same || mismatch)) || badPatient || noModality;

  async function run() {
    setBusy(true); setNote(''); setResult(null);
    const ref = patient || newRef();
    if (!patient) setPatient(ref);
    const name = m => MODALITIES.find(([c]) => c === m)?.[1] || m;
    const steps = [...list.map((s, i) => `Uploading scan 0${i + 1} (${name(s.modality)})`), ...(clip ? ['Uploading the ultrasound clip'] : []),
      `Running the AI model${list.length > 1 ? 's' : ''} and Grad-CAM`, 'Comparing with earlier scans and building the report'];
    let step = 0;
    const next = () => setProgress({ steps, current: ++step });
    setProgress({ steps, current: 0 });
    try {
      const ids = [];
      for (const s of list) {
        const key = [ref, s.id, s.modality, s.date].join('|');
        uploaded.current[key] ||= (await uploadStudy(s.file, s.modality, ref, s.date)).study_id;
        ids.push(uploaded.current[key]); next();
      }
      if (clip) {
        const key = [ref, clip.url].join('|');
        uploaded.current[key] ||= (await uploadStudy(clip.file, 'ULTRASOUND', ref)).study_id;
        next();
      }
      setResult(await analysePatient(ids, ref, next));
    } catch (e) { setNote(e.message); }
    setProgress(null); setBusy(false);
  }
  const R = result?.scans || [];
  const rep = result?.report;
  const earlier = rep ? rep.study_rows.length - list.length - (clip ? 1 : 0) : 0;
  const each = fn => list.map((s, i) => <p key={s.id}><b className="text-navy">Scan 0{i+1}: </b>{(R[i]?.notAnalysed && `Not analysed: ${R[i].notAnalysed}.`) || fn(R[i]) || 'Awaiting model output.'}</p>);
  const findings = r => r?.findings?.map(f => f.label).join(', ');

  return <main className="wrap space-y-8">
    {progress && <Progress {...progress} />}
    <section>
      <h2>Upload & analyse medical scans</h2>
      <label className="block mb-4 text-sm font-semibold">Patient identifier (optional, pseudonym only)
        <input value={patient} onChange={e => { setPatient(e.target.value.trim()); reset(); }} placeholder="e.g. case-014" className="block mt-1 rounded-lg border border-slate-300 px-3 py-2" />
        {badPatient && <span role="alert" className="block mt-1 font-normal text-red-700">Use up to 64 letters, digits, dots, dashes or underscores. Do not enter real names or hospital numbers.</span>}
        <span className="block mt-1 font-normal text-xs">Left empty, a random pseudonym is created. Earlier scans uploaded under the same identifier are compared in the report.</span></label>
      <fieldset disabled={busy} className="grid gap-4 md:grid-cols-2">
        {scans.map((s, i) => <div key={i} className="card" data-scan={i} onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); if (!busy) load(i, e.dataTransfer.files); }}>
          <h3>Scan 0{i+1} {i ? '(optional)' : '(required)'}</h3>
          {s ? <><Viewer scan={s} />
              <div className="flex justify-between gap-2 mt-2 text-sm"><span className="truncate">✓ Ready: {s.file.name}{s.dicomModality && ` (${s.dicomModality})`}</span><button onClick={() => put(i, null)} className="text-red-700 font-semibold">Remove</button></div>
              <div className="grid grid-cols-2 gap-2 mt-2 text-sm">
                <label className="font-semibold">Modality
                  <select value={s.modality} onChange={e => edit(i, { modality: e.target.value })} className="block w-full mt-1 rounded-lg border border-slate-300 px-2 py-2 bg-white">
                    <option value="">Choose…</option>
                    {MODALITIES.filter(([m]) => !s.nifti || m === 'MRI').map(([m, t]) => <option key={m} value={m}>{t}</option>)}
                  </select></label>
                <label className="font-semibold">Scan date
                  <input type="date" max={today()} value={s.date} onChange={e => edit(i, { date: e.target.value })} className="block w-full mt-1 rounded-lg border border-slate-300 px-2 py-1.5" /></label>
              </div>
              {!s.modality && <p role="alert" className="text-red-700 text-sm mt-1">Choose the modality so the right model is used.</p>}</>
            : <label className="mt-2 h-64 grid place-content-center text-center rounded-xl border-2 border-dashed border-teal/50 bg-mist cursor-pointer focus-within:ring-2">
              <span className="font-semibold text-teal">Upload image</span><span className="text-sm">or drag and drop PNG, JPG or DICOM (NIfTI for MRI)</span>
              <input type="file" accept=".png,.jpg,.jpeg,.dcm,.nii,.gz" className="sr-only" onChange={e => { load(i, e.target.files); e.target.value = ''; }} /></label>}
          {errors[i] && <p role="alert" className="text-red-700 text-sm mt-2">{errors[i]}</p>}
        </div>)}
      </fieldset>
      <fieldset disabled={busy}>
        <Ultrasound clip={clip} error={clipError} onPick={pickClip} onRemove={() => { if (clip) URL.revokeObjectURL(clip.url); setClip(null); setClipError(''); reset(); }} />
      </fieldset>
      {scans[1] && <label className="block mt-3"><input type="checkbox" checked={same} onChange={e => setSame(e.target.checked)} /> I confirm both scans belong to the same patient</label>}
      {mismatch && <p role="alert" className="text-red-700">The DICOM patient IDs do not match.</p>}
      {!scans[0] && scans[1] && <p role="alert" className="text-red-700">Add Scan 01 to continue.</p>}
      <button className="btn mt-4" disabled={blocked || busy} onClick={run}>{busy ? 'Analysing…' : 'Run analysis'}</button>
      {note && <p role="status" className="mt-3 rounded-xl bg-amber-50 p-3 text-amber-800">{note}</p>}
      {rep && earlier > 0 && <p role="status" className="mt-3 rounded-xl bg-sky p-3 text-navy">The report also includes {earlier} earlier stud{earlier === 1 ? 'y' : 'ies'} uploaded under “{rep.patient_ref}”.</p>}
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
          ['Confidence and uncertainty', r => r?.findings && `${r.findings.map(f => `${f.label}: ${f.text} (${f.statusText})`).join(', ')}. ${r.uncertain ? 'Uncertain: refer to doctor.' : 'Clinician review still required.'}`]]
          .map(([t, fn]) => <div key={t} className="card"><h3>{t}</h3>{list.length ? each(fn) : <p>Upload a scan to begin.</p>}</div>)}
      </div>
      <p className="text-sm mt-2">Model explanations are not confirmed medical causes.</p>
    </section>

    <section><h2>Patient-level analysis</h2><div className="card space-y-2">
      {rep ? <>
          <h3>Patient history</h3>
          <div className="overflow-x-auto"><table className="w-full text-sm text-left">
            <thead className="bg-teal text-white"><tr>{['#', 'Date', 'Modality', 'AI result', 'Probability', 'Status', 'Change'].map(h => <th key={h} className="px-2 py-1.5 font-semibold">{h}</th>)}</tr></thead>
            <tbody>{rep.history_rows.map((h, k) => <tr key={h.n} className={k % 2 ? 'bg-mist' : 'bg-sky'}>
              <td className="px-2 py-1.5">{h.n}</td><td className="px-2 py-1.5 whitespace-nowrap">{h.date}</td><td className="px-2 py-1.5">{h.modality_name}</td>
              <td className="px-2 py-1.5">{h.result}</td><td className="px-2 py-1.5">{h.probability_text}</td>
              <td className={`px-2 py-1.5 font-semibold ${{ positive: 'text-red-700', negative: 'text-teal', uncertain: 'text-amber-800' }[h.status] || 'text-slate-500'}`}>{h.status_text}</td>
              <td className="px-2 py-1.5" title={h.detail}>{h.change}{h.detail && h.change !== '-' ? <span className="block text-xs">{h.detail}</span> : null}</td>
            </tr>)}</tbody></table></div>
          <h3 className="pt-2">Cross-scan comparison</h3>{section(rep, 'Cross-scan comparison').filter(l => !l.startsWith('History, ')).map(l => <p key={l}>{l}</p>)}
          <h3 className="pt-2">Impression</h3>{section(rep, 'Impression').map(l => <p key={l}>{l}</p>)}
          <h3 className="pt-2">Recommendation</h3>{section(rep, 'Recommendation').map(l => <p key={l}>{l}</p>)}
        </>
        : <p>{list.length === 2 ? 'Run the analysis to compare the two scans.' : list.length ? 'One scan uploaded: individual analysis only.' : 'Upload two scans of one patient to compare them.'}</p>}
      <p className="text-sm">Scans are compared side by side. There is no fusion model, so no combined result is produced.</p>
    </div></section>

    <div className="flex flex-wrap gap-3">
      <button className="btn" disabled={blocked || busy} onClick={() => makeReport(list, patient, result, clip)}>Generate PDF report</button>
      <Link to="/" className="btn">Back to Home</Link>
    </div>
  </main>;
}
