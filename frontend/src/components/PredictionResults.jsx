import React from 'react';

export default function PredictionResults({
  predData,
  expData,
  onDownloadPdf,
  isDownloadingPdf
}) {
  if (!predData) {
    return (
      <div className="panel glass-card">
        <div className="panel-header">
          <h3>Model Output</h3>
          <span className="source-tag">No input loaded</span>
        </div>
        <div style={{ textAlign: 'center', padding: '48px 20px', color: 'var(--text-muted)' }}>
          <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1" style={{ marginBottom: 12 }}>
            <circle cx="12" cy="12" r="10"/>
            <line x1="12" y1="8" x2="12" y2="12"/>
            <line x1="12" y1="16" x2="12.01" y2="16"/>
          </svg>
          <p>Select or upload a chest CT scan to view the model prediction and attention maps</p>
        </div>
      </div>
    );
  }

  const cleanClass = predData.clean_class || predData.predicted_class?.replace(/\./g, ' ');
  const confPct = (predData.confidence * 100).toFixed(1);
  const probs = predData.clean_probabilities || predData.probabilities || {};
  const sortedProbs = Object.entries(probs).sort((a, b) => b[1] - a[1]);

  const nlp = expData?.nlp_explanation;

  return (
    <div className="panel glass-card">
      <div className="panel-header">
        <h3>Model Output</h3>
        <span className="source-tag">{predData.source || 'Scan Analyzed'}</span>
      </div>

      {/* Prediction */}
      <div className="diagnosis-callout">
        <div>
          <div className="callout-label">Model Prediction</div>
          <div className="callout-value">{cleanClass}</div>
        </div>
        <div className="confidence-pill">{confPct}% model confidence</div>
      </div>

      {/* Probability Bars (Flowchart Step 3) */}
      <div className="probability-section">
        <h4>Classification Probability Distribution</h4>
        <div className="prob-list">
          {sortedProbs.map(([clsName, prob], idx) => {
            const pct = (prob * 100).toFixed(1);
            const isTop = (clsName === cleanClass) || (clsName === predData.predicted_class);
            return (
              <div key={idx} className={`prob-row ${isTop ? 'top' : ''}`}>
                <div className="prob-info">
                  <span>{clsName}</span>
                  <strong>{pct}%</strong>
                </div>
                <div className="prob-bar-bg">
                  <div className="prob-bar-fill" style={{ width: `${pct}%` }}></div>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Everything below is text the API returned; nothing is filled in here. */}
      {nlp && (
        <div className="insights-section">
          <h4>Model Output</h4>
          <div className="insights-grid">
            {nlp.feature_list.map((f) => (
              <div className="insight-card" key={f.label}>
                <span className="insight-label">{f.label}</span>
                <strong className="insight-value">{f.value}</strong>
              </div>
            ))}
          </div>
          {nlp.location_note && <p className="subtext" style={{ marginTop: 10 }}>{nlp.location_note}</p>}
        </div>
      )}

      <div className="nlp-explanation-card">
        <h4>Explanation</h4>
        <p className="nlp-primary-text">
          {nlp ? nlp.primary_explanation : 'No explanation available for this image.'}
        </p>

        {nlp && (
          <div className="nlp-impression-box">
            <span className="impression-tag">Model Output Summary</span>
            <p>{nlp.model_summary}</p>
            <p style={{ marginTop: 8 }}>{nlp.next_step}</p>
          </div>
        )}
      </div>

      {/* Download PDF Report Button (Flowchart Step 7) */}
      <div className="report-export-section">
        <button className="pdf-download-btn" onClick={onDownloadPdf} disabled={isDownloadingPdf}>
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
            <polyline points="14 2 14 8 20 8"></polyline>
            <line x1="12" y1="18" x2="12" y2="12"></line>
            <line x1="9" y1="15" x2="15" y2="15"></line>
          </svg>
          {isDownloadingPdf ? 'Generating PDF Report...' : 'Download / Generate Report (PDF)'}
        </button>
      </div>
    </div>
  );
}
