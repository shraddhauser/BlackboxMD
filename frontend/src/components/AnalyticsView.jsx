import React from 'react';

const MODEL_CARD_URL = 'https://github.com/shraddhauser/BlackboxMD/blob/main/docs/MODEL_CARD.md';

// No performance figures here on purpose: they need the context given in the model card.
export default function AnalyticsView() {
  return (
    <div className="panel glass-card">
      <div className="panel-header">
        <h3>About the Model</h3>
      </div>
      <p style={{ fontSize: '0.9rem', color: 'var(--text-secondary)', lineHeight: 1.6 }}>
        Evaluation, intended use and limitations are described in the{' '}
        <a href={MODEL_CARD_URL} target="_blank" rel="noreferrer" style={{ color: 'var(--accent)' }}>model card</a>.
      </p>
    </div>
  );
}
