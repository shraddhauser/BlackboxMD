// Backend contract. Set VITE_API_URL when the Python service exists.
// Response: { scans: [{ modality, findings: [{label, confidence}], gradcam, where, why, uncertain }], fusion }
export async function analyse(scans, patientId) {
  const base = import.meta.env.VITE_API_URL;
  if (!base) throw new Error('The AI backend is not connected yet, so no predictions are shown.');
  const body = new FormData();
  scans.forEach(s => body.append('scans', s.file));
  body.append('patientId', patientId);
  const res = await fetch(`${base}/analyse`, { method: 'POST', body });
  if (!res.ok) throw new Error('Analysis failed. Check the server and try again.');
  return res.json();
}
