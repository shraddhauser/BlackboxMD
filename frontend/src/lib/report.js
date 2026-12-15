import { jsPDF } from 'jspdf';
export function makeReport(scans, patientId, result) {
  const pdf = new jsPDF(); let y = 18;
  const room = h => { if (y + h > 285) { pdf.addPage(); y = 18; } };
  const line = (text, size = 10, bold = false) => {
    pdf.setFontSize(size).setFont('helvetica', bold ? 'bold' : 'normal');
    pdf.splitTextToSize(text, 180).forEach(t => { room(6); pdf.text(t, 15, y); y += size * 0.55; });
    y += 2;
  };
  pdf.setFillColor(47,127,134).roundedRect(15, 10, 11, 11, 2, 2, 'F');
  pdf.setTextColor(255).setFontSize(18).text('+', 18.3, 17.8);
  pdf.setTextColor(23,50,77).text('BlackboxMD analysis report', 30, 18); y = 32;
  line(`Patient identifier: ${patientId || 'Not supplied'}`);
  line(`Created: ${new Date().toLocaleString()}`);
  if (!result) line('WARNING: No AI analysis was performed. This report contains upload details only.', 11, true);
  scans.forEach((s, i) => {
    const r = result?.scans?.[i];
    line(`Scan 0${i+1}: ${s.file.name}`, 13, true);
    line(`Modality: ${r?.modality || s.modality || 'Not determined'}`);
    const img = document.querySelector(`[data-scan="${i}"] canvas, [data-scan="${i}"] img`);
    if (img) { const w = img.naturalWidth || img.width, h = img.naturalHeight || img.height, k = 70 / Math.max(w, h); room(72); pdf.addImage(img, 'JPEG', 15, y, w*k, h*k); y += h*k + 6; }
    line(`Findings: ${r?.findings?.map(f => `${f.label} (${Math.round(f.confidence*100)}% confidence)`).join(', ') || 'Not available'}`);
    if (r?.gradcam) { room(72); pdf.addImage(r.gradcam, 15, y, 70, 70); y += 76; } else line('Grad-CAM: Not available');
    line(`Explanation: ${[r?.where, r?.why].filter(Boolean).join(' ') || 'Not available'}`);
    if (r?.uncertain) line('UNCERTAIN RESULT: refer for clinical review.', 11, true);
  });
  line('Patient-level fusion', 13, true); line(result?.fusion || 'Not performed');
  line('Doctor review', 13, true); line('Decision (accept / reject): ____________\n\nNotes: ______________________________\n\nName and signature: ___________________');
  line('Disclaimer: BlackboxMD is a decision-support project that is not clinically validated. AI output is not a diagnosis and must be reviewed by a qualified professional.', 9);
  pdf.save('BlackboxMD-report.pdf');
}
