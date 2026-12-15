// PDF report laid out like an EHR charting form (section bars + label/value boxes), in the site's colours.
// All wording comes from the backend report (reporting/report.py, template v2); this file only lays it out.
import { jsPDF } from 'jspdf';
import { section } from './api';

const NAVY = [23, 50, 77], TEAL = [47, 127, 134], SKY = [228, 241, 244], MIST = [245, 249, 250], TEXT = [51, 65, 85];
const WHITE = [255, 255, 255];
const STATUS_COLOUR = { positive: [185, 28, 28], negative: TEAL, uncertain: [146, 64, 14] };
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
    pdf.text('Research prototype - not a diagnosis', 210 - L, 16, { align: 'right' });
    y = 32;
  }
  const room = h => { if (y + h > BOTTOM) { pdf.addPage(); header(); } };
  function bar(title) {
    room(60); // a section bar always has its first block under it
    pdf.setFillColor(...NAVY).rect(L, y, W, 11, 'F');
    font(13.5, true, WHITE); pdf.text(title, L + 4, y + 7.6);
    y += 15;
  }
  function sub(title, keep = 14) { room(keep); font(11, true, NAVY); pdf.text(title, L, y + 4); y += 7.5; } // keep: room for what follows, so a heading is never left alone
  // one row of label/value boxes; cells: [[label, value, colour?], ...] sharing the width
  function row(cells) {
    const cw = W / cells.length;
    const laid = cells.map(([label, value, colour]) => ({ label: wrap(label, LABEL_W - 2, 9.5, true), value: wrap(value ?? '-', cw - LABEL_W - 5, 9.5, Boolean(colour)), colour }));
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
  function para(lines, { bullet = true, size = 9.5 } = {}) {
    for (const line of lines) {
      const text = wrap(line, W - 8, size);
      const h = text.length * LINE + 3;
      room(h);
      pdf.setFillColor(...MIST).rect(L, y, W, h, 'F');
      font(size); if (bullet) pdf.text('-', L + 2, y + 4.6);
      pdf.text(text, L + 6, y + 4.6);
      y += h + 1;
    }
    y += 2;
  }
  function images(items) { // items: [{src, caption}]
    const shown = items.filter(i => i.src);
    if (!shown.length) return;
    const size = 58;
    room(size + 10);
    shown.forEach((im, k) => {
      const x = L + k * (size + 8);
      try {
        const w = im.src.naturalWidth || im.src.width || 1, h = im.src.naturalHeight || im.src.height || 1, s = size / Math.max(w, h);
        const isData = typeof im.src === 'string';
        pdf.setFillColor(0, 0, 0).rect(x, y, size, size, 'F');
        if (isData) pdf.addImage(im.src, 'PNG', x, y, size, size);
        else pdf.addImage(im.src, 'JPEG', x + (size - w * s) / 2, y + (size - h * s) / 2, w * s, h * s);
      } catch { font(8); pdf.text('Image could not be added', x + 2, y + 6); }
      font(8, false, TEXT); pdf.text(im.caption, x, y + size + 4);
    });
    y += size + 8;
  }
  const original = i => document.querySelector(`[data-scan="${i}"] canvas, [data-scan="${i}"] img`);

  header();
  font(22, true, NAVY); pdf.text('Imaging Decision-Support Report', L, y + 6); y += 14;
  if (!rep) {
    pdf.setFillColor(254, 243, 199).rect(L, y, W, 9, 'F');
    font(10, true, STATUS_COLOUR.uncertain); pdf.text('No AI analysis was performed. This report contains upload details only.', L + 3, y + 6); y += 13;
  }

  // 1. Patient and study information
  bar('1. Patient and Study Information');
  row([['Patient ID', rep?.patient_ref || patientId || 'Not supplied'], ['Report ID', rep?.report_id || 'Not created']]);
  row([['Created', new Date().toLocaleString()], ['Template', rep ? `v${rep.template_version}` : '-']]);
  if (rep) {
    for (const s of rep.study_rows) {
      sub(`Study ${s.n}: ${s.modality_name}`, 30);
      row([['Study ID', s.study_id]]);
      row([['Scan date', s.scan_date_text], ['Modality', s.modality_name]]);
      row([['Input', s.source], ['Analysis', s.analysis, s.analysis === 'analysed' ? null : STATUS_COLOUR.uncertain]]);
      if (s.model_version) row([['Model', s.model_version]]);
    }
  } else {
    scans.forEach((s, i) => { sub(`Scan 0${i + 1}`); row([['File', s.file.name], ['Modality', s.modality || 'Not chosen']]); row([['Scan date', s.date || 'Not given']]); });
    if (clip) { sub('Lung ultrasound clip'); row([['File', clip.file.name], ['Status', 'In development, not analysed']]); }
  }

  // 2. Findings
  bar('2. Findings');
  if (rep) {
    for (const s of rep.study_rows) {
      sub(`Study ${s.n}: ${s.modality_name}`, 100); // heading, finding rows and images together
      const rows = rep.finding_rows.filter(r => r.study_id === s.study_id);
      if (!rows.length) { row([['Result', s.analysis, STATUS_COLOUR.uncertain]]); continue; }
      rows.forEach(r => {
        room(26); // keep a finding's two rows on one page
        row([['Finding', r.abnormality], ['Status', r.status_text, STATUS_COLOUR[r.status]]]);
        row([['Probability', `${r.probability_text} (model output)`], ['Location', r.location_text]]);
      });
      const i = result.scans.findIndex(v => v.studyId === s.study_id);
      images([{ src: i >= 0 ? original(i) : null, caption: 'Original' }, { src: result.heatmaps[s.study_id], caption: 'Grad-CAM evidence' }]);
    }
  } else para(['Not available: the scans were not analysed.']);

  // 3-5
  bar('3. Cross-Scan Comparison');
  if (rep?.changes.length) {
    rep.changes.forEach(c => row([['Studies', `${c.from_n} -> ${c.to_n} (${c.modality_name})`], ['Change', c.change, c.change === 'New' || c.change === 'Conflicting' ? STATUS_COLOUR.positive : NAVY]]));
    rep.changes.forEach(c => row([['Detail', `Study ${c.from_n} -> ${c.to_n}: ${c.detail}`]]));
  }
  para(rep ? section(rep, 'Cross-scan comparison').filter(l => !l.includes(' -> study ')) : ['Not available.']);
  bar('4. Impression');
  para(rep ? section(rep, 'Impression') : ['Not available.']);
  bar('5. Recommendation');
  para(rep ? section(rep, 'Recommendation') : ['Have a qualified clinician review the scans.', 'Do not act on this report alone; it is decision support, not a diagnosis.']);

  // 6. Explainability
  bar('6. Explainability');
  if (rep) {
    for (const e of rep.explainability_rows) {
      sub(`Study ${e.n}: ${e.modality_name}`, 100);
      row([['Explains', e.explains], ['Method', e.method]]);
      row([['Highlighted region', e.region_text]]);
      images([{ src: result.heatmaps[e.study_id], caption: `Grad-CAM, study ${e.n}` }]);
    }
    para(section(rep, 'Explainability').filter(l => !l.startsWith('Study ')));
  } else para(['Not available: no heatmaps without analysis.']);

  // Doctor review
  bar('Doctor Review');
  row([['Decision', 'Accept  /  Reject'], ['Date', '']]);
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
