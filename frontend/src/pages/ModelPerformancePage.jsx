import { useEffect, useState } from 'react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  BarChart,
  Bar,
} from 'recharts';
import api from '../api/client';

export default function ModelPerformancePage() {
  const [analytics, setAnalytics] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    api
      .get('/dashboard/ml-analytics')
      .then((res) => setAnalytics(res.data))
      .catch((err) => setError(err.response?.data?.error || 'Failed to load ML analytics from FastAPI.'))
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <div className="text-sm text-slate-500">Loading model performance analytics...</div>;
  if (error) {
    return (
      <div className="p-4 rounded-xl bg-red-50 dark:bg-red-950/40 border border-red-200 dark:border-red-900 text-sm text-red-700 dark:text-red-300">
        {error}
      </div>
    );
  }

  const evalM = analytics?.evaluation_metrics || {};
  const sweep = analytics?.threshold_sweep || {};
  const imbalance = analytics?.class_imbalance || {};
  const experiments = analytics?.experiments || [];
  const history = analytics?.training_history || {};
  const bach = analytics?.bach_generalization || {};

  const epochData = (history.loss || []).map((loss, idx) => ({
    epoch: idx + 1,
    trainLoss: Number(loss.toFixed(4)),
    valLoss: history.val_loss?.[idx] !== undefined ? Number(history.val_loss[idx].toFixed(4)) : null,
    trainAcc: history.accuracy?.[idx] !== undefined ? Number((history.accuracy[idx] * 100).toFixed(1)) : null,
    valAcc: history.val_accuracy?.[idx] !== undefined ? Number((history.val_accuracy[idx] * 100).toFixed(1)) : null,
  }));

  const splitChartData = Object.entries(imbalance.splits || {}).map(([name, info]) => ({
    split: name.toUpperCase(),
    Benign: info.benign,
    Malignant: info.malignant,
  }));

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Model Performance &amp; ML Analytics</h1>
        <p className="text-sm text-slate-500 dark:text-slate-400">
          Evaluated on {evalM.test_samples || 143} held-out BreaKHis slides across independent patients (zero data leakage).
        </p>
      </div>

      {/* Test KPIs */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4">
        {[
          { label: 'Accuracy', val: `${((evalM.accuracy || 0) * 100).toFixed(2)}%` },
          { label: 'Precision', val: `${((evalM.precision || 0) * 100).toFixed(2)}%` },
          { label: 'Sensitivity', val: `${((evalM.recall_sensitivity || 0) * 100).toFixed(2)}%` },
          { label: 'Specificity', val: `${((evalM.specificity || 0) * 100).toFixed(2)}%` },
          { label: 'F1-Score', val: (evalM.f1_score || 0).toFixed(4) },
          { label: 'ROC-AUC', val: (evalM.roc_auc || 0).toFixed(4) },
        ].map((k) => (
          <div key={k.label} className="p-4 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800">
            <div className="text-xs text-slate-500 uppercase">{k.label}</div>
            <div className="mt-1 text-xl font-bold">{k.val}</div>
          </div>
        ))}
      </div>

      {/* 1. Threshold Precision / Recall / Specificity Analysis */}
      <div className="p-5 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="font-semibold">Threshold Sensitivity &amp; Confidence Analysis</h2>
          <span className="text-xs px-2.5 py-1 rounded-full bg-blue-50 dark:bg-blue-950/60 text-blue-700 dark:text-blue-300">
            Optimal Youden&apos;s J Threshold: {sweep.optimal_threshold || 0.8}
          </span>
        </div>
        <p className="text-xs text-slate-500 dark:text-slate-400">
          {sweep.calibration_note}
        </p>
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={sweep.points || []}>
              <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.2} />
              <XAxis dataKey="threshold" />
              <YAxis domain={[0, 1]} />
              <Tooltip />
              <Legend />
              <Line type="monotone" dataKey="precision" name="Precision" stroke="#2563eb" strokeWidth={2} />
              <Line type="monotone" dataKey="recall" name="Recall (Sensitivity)" stroke="#059669" strokeWidth={2} />
              <Line type="monotone" dataKey="specificity" name="Specificity" stroke="#d97706" strokeWidth={2} />
              <Line type="monotone" dataKey="f1_score" name="F1-Score" stroke="#7c3aed" strokeWidth={2} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* 2. Training Convergence & Class Distribution */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="p-5 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-3">
          <h2 className="font-semibold">Training vs Validation Loss</h2>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={epochData}>
                <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.2} />
                <XAxis dataKey="epoch" />
                <YAxis />
                <Tooltip />
                <Legend />
                <Line type="monotone" dataKey="trainLoss" name="Train Loss" stroke="#2563eb" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="valLoss" name="Val Loss" stroke="#dc2626" dot={false} strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="p-5 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-3">
          <h2 className="font-semibold">Class Imbalance Across Patient-Isolated Splits</h2>
          <p className="text-xs text-slate-500">
            Computed Train Class Weights: Benign(0) = {imbalance.computed_class_weights?.benign_0} · Malignant(1) ={' '}
            {imbalance.computed_class_weights?.malignant_1}
          </p>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={splitChartData}>
                <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.2} />
                <XAxis dataKey="split" />
                <YAxis />
                <Tooltip />
                <Legend />
                <Bar dataKey="Benign" fill="#059669" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Malignant" fill="#e11d48" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* 3. Imbalance Mitigation Before vs After */}
      <div className="p-5 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-3">
        <h2 className="font-semibold">Class Imbalance Handling: Before vs After</h2>
        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left">
            <thead className="text-xs uppercase text-slate-500 border-b border-slate-200 dark:border-slate-800">
              <tr>
                <th className="py-2 pr-4">Stage</th>
                <th className="py-2 pr-4">Accuracy</th>
                <th className="py-2 pr-4">Sensitivity</th>
                <th className="py-2 pr-4">Specificity</th>
                <th className="py-2 pr-4">ROC-AUC</th>
                <th className="py-2">Notes</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {(imbalance.mitigation_comparison || []).map((row) => (
                <tr key={row.stage}>
                  <td className="py-3 pr-4 font-medium">{row.stage}</td>
                  <td className="py-3 pr-4">{(row.accuracy * 100).toFixed(2)}%</td>
                  <td className="py-3 pr-4">{(row.sensitivity * 100).toFixed(2)}%</td>
                  <td className="py-3 pr-4">{(row.specificity * 100).toFixed(2)}%</td>
                  <td className="py-3 pr-4">{row.roc_auc.toFixed(4)}</td>
                  <td className="py-3 text-xs text-slate-500">{row.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* 4. Experiment Tracking & Scratch CNN Comparison */}
      <div className="p-5 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-3">
        <h2 className="font-semibold">Scratch CNN Architecture Comparison &amp; Experiment Tracking</h2>
        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left">
            <thead className="text-xs uppercase text-slate-500 border-b border-slate-200 dark:border-slate-800">
              <tr>
                <th className="py-2 pr-4">Exp ID</th>
                <th className="py-2 pr-4">Architecture</th>
                <th className="py-2 pr-4">Params</th>
                <th className="py-2 pr-4">Epochs</th>
                <th className="py-2 pr-4">Accuracy</th>
                <th className="py-2 pr-4">ROC-AUC</th>
                <th className="py-2">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {experiments.map((exp) => (
                <tr key={exp.experiment_id}>
                  <td className="py-3 pr-4 font-mono text-xs">{exp.experiment_id}</td>
                  <td className="py-3 pr-4 font-medium">{exp.architecture}</td>
                  <td className="py-3 pr-4">{exp.parameters?.toLocaleString()}</td>
                  <td className="py-3 pr-4">{exp.epochs}</td>
                  <td className="py-3 pr-4">
                    {exp.metrics ? `${(exp.metrics.accuracy * 100).toFixed(2)}%` : '—'}
                  </td>
                  <td className="py-3 pr-4">
                    {exp.metrics ? exp.metrics.roc_auc.toFixed(4) : '—'}
                  </td>
                  <td className="py-3">
                    <span className="text-xs px-2 py-0.5 rounded-full bg-slate-100 dark:bg-slate-800">
                      {exp.status}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* 5. External BACH Generalization */}
      <div className="p-5 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-2">
        <h2 className="font-semibold">External BACH Generalization (Separated from Primary Test Set)</h2>
        <p className="text-xs text-slate-500 dark:text-slate-400">
          {bach.available
            ? `BACH dataset detected (${bach.total_images} images). Ready for cross-center domain shift evaluation.`
            : bach.instructions}
        </p>
      </div>
    </div>
  );
}
