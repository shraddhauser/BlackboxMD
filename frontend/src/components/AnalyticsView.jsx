import React from 'react';
// Read at build time, so the numbers shown are always the ones evaluate.py wrote.
import metrics from '../../../results/metrics_v3_cv.json';

const LABELS = {
  'adenocarcinoma': 'Adenocarcinoma',
  'large.cell.carcinoma': 'Large Cell Carcinoma',
  'normal': 'Normal Tissue',
  'squamous.cell.carcinoma': 'Squamous Cell Carcinoma'
};

const pct = ({ mean, std }) => `${(mean * 100).toFixed(1)}% ± ${(std * 100).toFixed(1)}%`;
const num = ({ mean, std }) => `${mean.toFixed(3)} ± ${std.toFixed(3)}`;

export default function AnalyticsView() {
  const { summary, class_names: classNames, aggregated_confusion_matrix: matrix, n_folds: nFolds, n_images: nImages } = metrics;
  const foldAccuracies = metrics.folds.map((f) => `${(f.accuracy * 100).toFixed(1)}%`).join(', ');

  return (
    <div className="grid-2col">
      <div className="panel glass-card">
        <div className="panel-header">
          <h3>Grouped {nFolds}-Fold Cross-Validation</h3>
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: 12, marginBottom: 20 }}>
          <div className="insight-card">
            <span className="insight-label">Architecture</span>
            <strong className="insight-value">DenseNet-121</strong>
          </div>
          <div className="insight-card">
            <span className="insight-label">Images (each tested once)</span>
            <strong className="insight-value">{nImages}</strong>
          </div>
          <div className="insight-card">
            <span className="insight-label">Accuracy (mean ± std)</span>
            <strong className="insight-value">{pct(summary.accuracy)}</strong>
          </div>
          <div className="insight-card">
            <span className="insight-label">Macro-F1 (mean ± std)</span>
            <strong className="insight-value">{num(summary.macro_f1)}</strong>
          </div>
        </div>

        <h4 style={{ fontSize: '0.9rem', marginBottom: 12, color: 'var(--text-secondary)' }}>Recall per Class</h4>
        <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.85rem' }}>
          <thead>
            <tr style={{ borderBottom: '1px solid var(--border-card)', textAlign: 'left' }}>
              <th style={{ padding: '8px 0' }}>Class</th>
              <th>Recall (mean ± std)</th>
              <th>Images</th>
            </tr>
          </thead>
          <tbody>
            {classNames.map((cls, i) => (
              <tr key={cls} style={{ borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                <td style={{ padding: '10px 0' }}>{LABELS[cls] || cls}</td>
                <td style={{ color: 'var(--accent)' }}>{num(summary.per_class_recall[cls])}</td>
                <td>{matrix[i].reduce((a, b) => a + b, 0)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="subtext" style={{ marginTop: 16 }}>Source: results/metrics_v3_cv.json</p>
      </div>

      <div className="panel glass-card">
        <div className="panel-header">
          <h3>How to Read These Numbers</h3>
        </div>
        <p style={{ fontSize: '0.9rem', color: 'var(--text-secondary)', lineHeight: 1.6, marginBottom: 16 }}>
          They describe the five cross-validation models. The model running in this app is a separate checkpoint,
          so its accuracy may differ. Accuracy per fold: {foldAccuracies}.
        </p>
        <p style={{ fontSize: '0.9rem', color: 'var(--text-secondary)', lineHeight: 1.6, marginBottom: 16 }}>
          Near-duplicate images were kept on one side of each split. The dataset has no patient IDs, so some leakage
          may remain. Confidence values are not reliably calibrated.
        </p>

        <div className="insight-card" style={{ marginBottom: 12 }}>
          <span className="insight-label">Cross-Validation Training</span>
          <strong className="insight-value" style={{ fontSize: '0.85rem' }}>ImageNet pretraining • AdamW, cosine annealing • 12 epochs, best by validation accuracy</strong>
        </div>

        <div className="insight-card" style={{ marginBottom: 12 }}>
          <span className="insight-label">Input Preprocessing</span>
          <strong className="insight-value" style={{ fontSize: '0.85rem' }}>256×256 RGB Tensor • ImageNet Normalization (mean=[0.485, 0.456, 0.406])</strong>
        </div>

        <div className="insight-card">
          <span className="insight-label">Explainability Hooks</span>
          <strong className="insight-value" style={{ fontSize: '0.85rem' }}>model.features.denseblock4 (Forward & Backward Gradients)</strong>
        </div>
      </div>
    </div>
  );
}
