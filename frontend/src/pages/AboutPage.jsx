export default function AboutPage() {
  return (
    <div className="max-w-4xl space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">About &amp; Clinical Ethics</h1>
        <p className="text-sm text-slate-500 dark:text-slate-400">
          Architecture overview, dataset citation, and regulatory limitations.
        </p>
      </div>

      <div className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-3">
        <h2 className="font-semibold">System Architecture</h2>
        <pre className="p-4 rounded-lg bg-slate-50 dark:bg-slate-950 text-xs overflow-x-auto border border-slate-200 dark:border-slate-800">
{`React + Vite + Tailwind Frontend
        │
        ▼ (REST + JWT)
Node.js + Express Backend ──── MongoDB (Users & Prediction Metadata)
        │
        ▼ (HTTP Multipart Inference)
Python FastAPI ML Service
        │
        ▼
ImprovedHistoCNN_v2_Scratch (160x160 RGB, Grad-CAM, Youden's J Threshold)`}
        </pre>
      </div>

      <div className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-2 text-sm text-slate-600 dark:text-slate-300">
        <h2 className="font-semibold text-slate-900 dark:text-white">Dataset Citation</h2>
        <p>
          Spanhol, F. A., Oliveira, L. S., Petitjean, C., &amp; Heutte, L. (2016).{' '}
          <em>A Dataset for Breast Cancer Histopathological Image Classification.</em>{' '}
          IEEE Transactions on Biomedical Engineering, 63(7), 1455–1462.
        </p>
      </div>

      <div className="p-5 rounded-xl bg-amber-50 dark:bg-amber-950/30 border border-amber-200 dark:border-amber-900 text-sm text-amber-800 dark:text-amber-300 space-y-2">
        <h2 className="font-semibold">Regulatory &amp; Ethical Disclaimer</h2>
        <p>
          HistopathAI is an academic deep learning research demonstration. It is not an FDA-cleared or CE-marked medical device
          and must never be used for primary clinical diagnosis, screening, or therapeutic decisions.
        </p>
      </div>
    </div>
  );
}
