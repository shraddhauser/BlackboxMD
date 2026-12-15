// Client for the FastAPI backend (backend/main.py).
// Dev: Vite proxies /api to http://127.0.0.1:8000. Built app: served by the backend itself, same origin.
// Override with VITE_API_URL if the backend runs elsewhere.
const BASE = (import.meta.env.VITE_API_URL ?? (import.meta.env.DEV ? '/api' : '')).replace(/\/$/, '');

export const MODALITIES = [['XRAY', 'Chest X-ray'], ['CT', 'Lung CT'], ['MRI', 'Cardiac MRI']];
export const PATIENT_RE = /^[A-Za-z0-9._-]{1,64}$/;

async function call(path, init) {
  let res;
  try { res = await fetch(BASE + path, init); }
  catch { throw new Error('The AI backend cannot be reached. Start it with run.bat and try again.'); }
  if (!res.ok) {
    let detail;
    try { detail = (await res.json()).detail; } catch { /* not JSON */ }
    if (Array.isArray(detail)) detail = detail.map(d => d.msg).join('; ');
    throw new Error(detail ? `The backend refused the request: ${detail}` : `Request failed (${res.status}).`);
  }
  return res.json();
}

async function dataUrl(path) {
  try {
    const blob = await (await fetch(BASE + path)).blob();
    return await new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = no; r.readAsDataURL(blob); });
  } catch { return null; }
}

export async function uploadStudy(file, modality, patientRef, scanDate) {
  const body = new FormData();
  body.append('file', file);
  body.append('modality', modality);
  body.append('patient_ref', patientRef);
  if (scanDate) body.append('scan_date', scanDate);
  return call('/studies', { method: 'POST', body });
}

export const section = (report, title) => report?.sections?.find(s => s.title === title)?.lines || [];

// studyIds: the study_id of each scan on screen, in order (already uploaded).
// Returns { scans: [view per scan], report, heatmaps: {study_id: dataURL} }.
export async function analysePatient(studyIds, patientRef, onStep = () => {}) {
  const a = await call(`/patients/${encodeURIComponent(patientRef)}/analyze`, { method: 'POST' });
  onStep();
  const report = await call(a.report_url);
  const heatmaps = {};
  await Promise.all(report.explainability_rows.filter(r => r.heatmap).map(async r => { heatmaps[r.study_id] = await dataUrl(r.heatmap); }));
  const byId = Object.fromEntries(a.studies.map(s => [s.study_id, s]));
  const scans = studyIds.map(id => {
    const fj = byId[id];
    if (!fj) return { notAnalysed: 'Study not found in the analysis.' };
    if (fj.status === 'not_analysed') return { studyId: id, modality: fj.modality, notAnalysed: fj.reason };
    const rows = report.finding_rows.filter(r => r.study_id === id);
    const top = rows[0];
    return {
      studyId: id,
      modality: top.modality_name,
      findings: rows.map(r => ({ label: r.abnormality, confidence: r.probability, text: r.probability_text, status: r.status, statusText: r.status_text })),
      gradcam: heatmaps[id] || null,
      where: top.location_text,
      why: `Grad-CAM marks the image regions that most increased the model's score for "${top.abnormality}". It shows what the model looked at, not a confirmed medical cause.`,
      uncertain: rows.some(r => r.status === 'uncertain'),
    };
  });
  return { scans, report, heatmaps };
}
