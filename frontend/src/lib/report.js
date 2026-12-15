// PDF report laid out like an EHR charting form (section bars, label/value boxes, tables), in the site's colours.
// All wording and numbers come from the backend report (reporting/report.py, template v3); this file only lays it out.
import { jsPDF } from 'jspdf';
import { section } from './api';

const NAVY = [23, 50, 77], TEAL = [47, 127, 134], SKY = [228, 241, 244], MIST = [245, 249, 250], TEXT = [51, 65, 85];
const WHITE = [255, 255, 255], TRACK = [214, 228, 232];
const STATUS_COLOUR = { positive: [185, 28, 28], negative: TEAL, uncertain: [146, 64, 14], not_analysed: [100, 116, 139] };
const CHANGE_COLOUR = { New: STATUS_COLOUR.positive, Conflicting: STATUS_COLOUR.positive, Changed: STATUS_COLOUR.uncertain, 'Not compared': STATUS_COLOUR.uncertain };
const L = 15, W = 180, BOTTOM = 276, LINE = 4.3, LABEL_W = 33;
const DISCLAIMER_SHORT = 'Decision support only - not a diagnosis. Research prototype, not clinically validated. A qualified clinician must review the images and the clinical picture.';

export function makeReport(scans, patientId, result, clip) {
  const pdf = new jsPDF({ unit: 'mm', format: 'a4' });
  const rep = result?.report;
  let y = 0;

  const font = (size, bold = false, colour = TEXT) => pdf.setFont('helvetica', bold ? 'bold' : 'normal').setFontSize(size).setTextColor(...colour);
  const wrap = (text, width, size = 9.5, bold = false) => { font(size, bold); return pdf.splitTextToSize(String(text ?? ''), width); };
  function header() {
    pdf.setFillColor(...SKY).rect(0, 0, 210, 24, 'F');
    pdf.setFillColor(...TEAL).roundedRect(L, 6, 12, 12, 2, 2, 'F');
    font(17, true, WHITE); pdf.text('+', L + 6, 14.9, { align: 'center' });
    font(19, true, NAVY); pdf.text('Blackbox', L + 15, 15);
    const w = pdf.getTextWidth('Blackbox'); pdf.setTextColor(...TEAL).text('MD', L + 15 + w, 15);
    font(9, false, NAVY);
    pdf.text('Imaging decision-support report', 210 - L, 11, { align: 'right' });
    pdf.text(`Patient ${rep?.patient_ref || patientId || '-'}  |  research prototype, not a diagnosis`, 210 - L, 16, { align: 'right' });
    y = 32;
  }
  const room = h => { if (y + h > BOTTOM) { pdf.addPage(); header(); return true; } return false; };
  function bar(title, note) {
    room(60); // a section bar always has its first block under it
    pdf.setFillColor(...NAVY).rect(L, y, W, 11, 'F');
    font(13.5, true, WHITE); pdf.text(title, L + 4, y + 7.6);
    if (note) { font(8.5, false, SKY); pdf.text(note, L + W - 4, y + 7.3, { align: 'right' }); }
    y += 15;
  }
  function sub(title, keep = 14, colour = NAVY) { room(keep); font(11, true, colour); pdf.text(title, L, y + 4); y += 7.5; }
  function small(title) { room(12); font(9.5, true, TEAL); pdf.text(title.toUpperCase(), L, y + 3.5); y += 6; }
  // one row of label/value boxes; cells: [[label, value, colour?], ...] sharing the width
  function row(cells) {
    const cw = W / cells.length;
    const laid = cells.map(([label, value, colour]) => ({ label: wrap(label, LABEL_W - 2, 9.5, true), value: wrap(value || '-', cw - LABEL_W - 5, 9.5, Boolean(colour)), colour }));
    const h = Math.max(...laid.map(c => Math.max(c.label.length, c.value.length))) * LINE + 4;
    room(h + 2);
    laid.forEach((c, k) => {
      const x = L + k * cw;
      font(9.5, true, NAVY); pdf.text(c.label, x, y + 5);
      pdf.setFillColor(...SKY).rect(x + LABEL_W, y, cw - LABEL_W - (k < cells.length - 1 ? 3 : 0), h, 'F');
      font(9.5, Boolean(c.colour), c.colour || TEXT); pdf.text(c.value, x + LABEL_W + 2, y + 5);
    });
    y += h + 2;
  }
  function para(lines, { bullet = true, size = 9.5, fill = MIST } = {}) {
    for (const line of lines) {
      const text = wrap(line, W - 8, size);
      const h = text.length * LINE + 3;
      room(h);
      pdf.setFillColor(...fill).rect(L, y, W, h, 'F');
      font(size); if (bullet) pdf.text('-', L + 2, y + 4.6);
      pdf.text(text, L + 6, y + 4.6);
      y += h + 1;
    }
    y += 2;
  }
  // table: cols [{title, w, key, colour?(row), bold?}], header repeats after a page break
  function table(cols, rows) {
    const head = () => {
      pdf.setFillColor(...TEAL).rect(L, y, W, 8, 'F');
      let x = L; cols.forEach(c => { font(8.5, true, WHITE); pdf.text(c.title, x + 2, y + 5.4); x += c.w; });
      y += 8;
    };
    room(20); head();
    rows.forEach((r, k) => {
      const cells = cols.map(c => wrap(r[c.key] ?? '-', c.w - 4, 8.5, Boolean(c.colour)));
      const h = Math.max(...cells.map(t => t.length)) * 3.9 + 3.5;
      if (room(h)) head();
      pdf.setFillColor(...(k % 2 ? MIST : SKY)).rect(L, y, W, h, 'F');
      let x = L;
      cols.forEach((c, i) => { font(8.5, Boolean(c.colour), c.colour?.(r) || TEXT); pdf.text(cells[i], x + 2, y + 4.6); x += c.w; });
      y += h;
    });
    y += 4;
  }
  // horizontal bars: one per class score, the chosen class in its status colour
  function scoreBars(scores, status) {
    const labW = 58, pctW = 16, trackW = W - labW - pctW;
    room(scores.length * 7 + 4);
    scores.forEach((s, k) => {
      font(9, k === 0, k === 0 ? NAVY : TEXT); pdf.text(s.label, L, y + 4);
      pdf.setFillColor(...TRACK).rect(L + labW, y + 0.8, trackW, 4.4, 'F');
      pdf.setFillColor(...(k === 0 ? (STATUS_COLOUR[status] || TEAL) : [120, 160, 170])).rect(L + labW, y + 0.8, Math.max(0.6, trackW * s.probability), 4.4, 'F');
      font(9, k === 0, k === 0 ? NAVY : TEXT); pdf.text(s.text, L + W, y + 4, { align: 'right' });
      y += 7;
    });
    y += 2;
  }
  function images(items, size = 58) { // items: [{src, caption}]
    const shown = items.filter(i => i.src);
    if (!shown.length) return;
    room(size + 10);
    shown.forEach((im, k) => {
      const x = L + k * (size + 8);
      try {
        const w = im.src.naturalWidth || im.src.width || 1, h = im.src.naturalHeight || im.src.height || 1, s = size / Math.max(w, h);
        pdf.setFillColor(0, 0, 0).rect(x, y, size, size, 'F');
        if (typeof im.src === 'string') pdf.addImage(im.src, 'PNG', x, y, size, size);
        else pdf.addImage(im.src, 'JPEG', x + (size - w * s) / 2, y + (size - h * s) / 2, w * s, h * s);
      } catch { font(8); pdf.text('Image could not be added', x + 2, y + 6); }
      font(8, false, TEXT); pdf.text(im.caption, x, y + size + 4);
    });
    y += size + 8;
  }
  const original = i => document.querySelector(`[data-scan="${i}"] canvas, [data-scan="${i}"] img`);
  const scanIndex = id => result?.scans.findIndex(v => v.studyId === id) ?? -1;

  header();
  font(22, true, NAVY); pdf.text('Imaging Decision-Support Report', L, y + 6); y += 10;
  font(9.5); pdf.text(`Created ${new Date().toLocaleString()}  |  Report ${rep?.report_id?.slice(0, 12) || 'not created'}  |  Template v${rep?.template_version || '-'}`, L, y + 3); y += 8;
  if (!rep) {
    pdf.setFillColor(254, 243, 199).rect(L, y, W, 9, 'F');
    font(10, true, STATUS_COLOUR.uncertain); pdf.text('No AI analysis was performed. This report contains upload details only.', L + 3, y + 6); y += 13;
  }

  // Summary at a glance
  if (rep) {
    const ai = rep.ai_rows;
    const overall = section(rep, 'Impression').find(l => l.startsWith('Overall impression')) || '';
    const lines = ai.map(r => ({ r, text: wrap(`Study ${r.n} - ${r.modality_name} (${r.scan_date}): ${r.result}, ${r.probability_text}. ${r.status_text}.`, W - 14, 10, true) }));
    const notAn = rep.study_rows.filter(s => s.analysis !== 'analysed');
    const ov = wrap(overall, W - 10, 9.5);
    const h = 12 + lines.reduce((a, l) => a + l.text.length * 4.6 + 1.5, 0) + notAn.length * 6 + ov.length * LINE + 4;
    room(h);
    pdf.setFillColor(...SKY).rect(L, y, W, h, 'F'); pdf.setFillColor(...TEAL).rect(L, y, 2, h, 'F');
    font(12, true, NAVY); pdf.text('Summary at a glance', L + 6, y + 7); let yy = y + 13;
    lines.forEach(({ r, text }) => {
      pdf.setFillColor(...(STATUS_COLOUR[r.status] || TEAL)).circle(L + 8, yy - 1.3, 1.3, 'F');
      font(10, true, STATUS_COLOUR[r.status] || NAVY); pdf.text(text, L + 12, yy); yy += text.length * 4.6 + 1.5;
    });
    notAn.forEach(s => { font(9.5, false, STATUS_COLOUR.not_analysed); pdf.text(`Study ${s.n} - ${s.modality_name}: not analysed (${s.analysis.replace('not analysed: ', '').split(':')[0]}).`, L + 12, yy); yy += 6; });
    font(9.5, false, TEXT); pdf.text(ov, L + 6, yy + 1);
    y += h + 5;
  }

  // 1. Patient and study information
  bar('1. Patient and Study Information');
  row([['Patient ID', rep?.patient_ref || patientId || 'Not supplied'], ['Studies', rep ? `${rep.study_rows.length} (oldest first)` : String(scans.length)]]);
  if (rep) {
    table([
      { title: '#', w: 8, key: 'n' }, { title: 'Modality', w: 28, key: 'modality_name' }, { title: 'Scan date', w: 36, key: 'scan_date_text' },
      { title: 'Input', w: 26, key: 'source' }, { title: 'Analysis / model', w: 82, key: 'detail', colour: r => (r.analysis === 'analysed' ? null : STATUS_COLOUR.uncertain) },
    ], rep.study_rows.map(s => ({ ...s, n: String(s.n), detail: s.analysis === 'analysed' ? `Analysed by ${s.model_version}` : s.analysis })));
  } else {
    scans.forEach((s, i) => { sub(`Scan 0${i + 1}`); row([['File', s.file.name], ['Modality', s.modality || 'Not chosen']]); row([['Scan date', s.date || 'Not given']]); });
    if (clip) { sub('Lung ultrasound clip'); row([['File', clip.file.name], ['Status', 'In development, not analysed']]); }
  }

  // 2. Findings: what the AI found
  const latest = rep ? Object.values(Object.fromEntries(rep.ai_rows.map(r => [r.modality, r]))).sort((a, b) => a.n - b.n) : [];
  const earlier = rep ? rep.ai_rows.filter(r => !latest.includes(r)) : [];
  bar('2. Findings: What the AI Found', earlier.length ? 'latest scan of each type' : '');
  if (rep) {
    if (earlier.length) para([`Shown in full: the latest scan of each type. Earlier scans (study ${earlier.map(r => r.n).join(', ')}) are listed with their results in the history table (section 3).`], { bullet: false, fill: SKY });
    for (const r of latest) {
      sub(`Study ${r.n}: ${r.modality_name}  (${r.scan_date})`, 75);
      row([['AI result', r.result, STATUS_COLOUR[r.status]], ['Status', r.status_text, STATUS_COLOUR[r.status]]]);
      row([['Probability', `${r.probability_text} (model output)`], ['Location', r.region_text]]);
      row([['Model checks', r.scope]]);
      room(r.scores.length * 7 + 12); small('Score for every class the model knows'); // heading stays with its bars
      scoreBars(r.scores, r.status);
      const i = scanIndex(r.study_id);
      images([{ src: i >= 0 ? original(i) : null, caption: 'Original scan' }, { src: result.heatmaps[r.study_id], caption: 'Grad-CAM: where the model looked' }], 52);
      if (r.about) {
        small(`About this finding: ${r.result}`);
        para([r.about, `On imaging: ${r.imaging}`, `Usual next step: ${r.next}`]);
      }
    }
    rep.study_rows.filter(s => s.analysis !== 'analysed').forEach(s => {
      sub(`Study ${s.n}: ${s.modality_name}`, 30, STATUS_COLOUR.not_analysed);
      row([['Result', s.analysis, STATUS_COLOUR.uncertain]]);
    });
  } else para(['Not available: the scans were not analysed.']);

  // 3. Cross-scan comparison and history
  bar('3. Cross-Scan Comparison and History');
  if (rep) {
    small('Patient history (all studies under this patient ID, oldest first)');
    table([
      { title: '#', w: 8, key: 'n' }, { title: 'Date', w: 22, key: 'date' }, { title: 'Modality', w: 26, key: 'modality_name' },
      { title: 'AI result', w: 40, key: 'result' }, { title: 'Prob.', w: 16, key: 'probability_text' },
      { title: 'Status', w: 30, key: 'status_text', colour: r => STATUS_COLOUR[r.status] },
      { title: 'Change', w: 38, key: 'changeText', colour: r => CHANGE_COLOUR[r.change] || NAVY },
    ], rep.history_rows.map(h => ({ ...h, n: String(h.n), changeText: h.detail && h.change !== '-' ? `${h.change}: ${h.detail}` : h.change })));
    if (rep.history_rows.length === 1) para(['This is the first study for this patient ID. Upload later scans under the same ID to see changes over time.']);
    para(section(rep, 'Cross-scan comparison').filter(l => !l.startsWith('History, ') && !l.includes(' -> study ')));
  } else para(['Not available.']);

  bar('4. Impression');
  para(rep ? section(rep, 'Impression') : ['Not available.']);
  bar('5. Recommendation');
  para(rep ? section(rep, 'Recommendation') : ['Have a qualified clinician review the scans.', 'Do not act on this report alone; it is decision support, not a diagnosis.']);

  // 6. Explainability: how the AI found it
  bar('6. Explainability: How the AI Found It');
  if (rep) {
    for (const r of latest) {
      sub(`${r.modality_name} model`, 70);
      small('How the model reached its result');
      para(r.how.map((step, k) => `${k + 1}. ${step}`), { bullet: false });
      rep.explainability_rows.filter(e => rep.ai_rows.find(a => a.study_id === e.study_id)?.modality === r.modality)
        .forEach(e => row([[`Study ${e.n}`, `Grad-CAM for "${e.explains}": ${e.region_text}`]]));
      small('How reliable this model is (held-out test data)');
      para(r.reliability.concat(r.reliability_source ? [`Source: ${r.reliability_source}. Model: ${r.model_version}.`] : []), { fill: [254, 249, 236] });
    }
    para(section(rep, 'Explainability').filter(l => !l.startsWith('Study ')));
  } else para(['Not available: no heatmaps without analysis.']);

  // Doctor review
  bar('Doctor Review');
  row([['Decision', 'Agree  /  Disagree  /  Needs more tests'], ['Date', '']]);
  room(30); font(9.5, true, NAVY); pdf.text('Notes', L, y + 5); pdf.setFillColor(...SKY).rect(L + LABEL_W, y, W - LABEL_W, 24, 'F'); y += 26;
  row([['Name and signature', '']]);

  // footer on every page
  const pages = pdf.getNumberOfPages();
  for (let p = 1; p <= pages; p++) {
    pdf.setPage(p);
    pdf.setDrawColor(...SKY).line(L, 282, L + W, 282);
    font(7.5, false, TEXT); pdf.text(pdf.splitTextToSize(DISCLAIMER_SHORT, W - 25), L, 286);
    pdf.text(`Page ${p} of ${pages}`, L + W, 286, { align: 'right' });
  }
  const name = (rep?.patient_ref || patientId || 'report').replace(/[^A-Za-z0-9._-]/g, '');
  pdf.save(`BlackboxMD-report-${name}.pdf`);
  return pdf;
}
