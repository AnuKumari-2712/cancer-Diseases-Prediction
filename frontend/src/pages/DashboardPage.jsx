import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { Microscope, Activity, CheckCircle2, AlertTriangle, ArrowRight } from 'lucide-react';
import api from '../api/client';

export default function DashboardPage() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    api
      .get('/dashboard/stats')
      .then((res) => setData(res.data))
      .catch((err) => setError(err.response?.data?.error || 'Failed to load dashboard stats.'))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return <div className="text-sm text-slate-500">Loading dashboard metrics...</div>;
  }

  if (error) {
    return (
      <div className="p-4 rounded-xl bg-red-50 dark:bg-red-950/40 border border-red-200 dark:border-red-900 text-sm text-red-700 dark:text-red-300">
        {error}
      </div>
    );
  }

  const stats = data?.stats || {};
  const recent = data?.recentPredictions || [];
  const ml = data?.mlService || {};

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Research Dashboard</h1>
          <p className="text-sm text-slate-500 dark:text-slate-400">
            Overview of your analyzed histopathology slides and FastAPI ML service status.
          </p>
        </div>
        <Link
          to="/analyze"
          className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-blue-600 hover:bg-blue-700 text-white text-sm font-medium self-start"
        >
          <Microscope className="w-4 h-4" />
          <span>New Slide Analysis</span>
        </Link>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="p-5 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800">
          <div className="text-xs font-medium uppercase tracking-wider text-slate-500">Total Slides Analyzed</div>
          <div className="mt-2 text-3xl font-bold">{stats.totalPredictions ?? 0}</div>
          <div className="mt-1 text-xs text-slate-500">Saved in your account</div>
        </div>
        <div className="p-5 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800">
          <div className="text-xs font-medium uppercase tracking-wider text-slate-500">Benign Classifications</div>
          <div className="mt-2 text-3xl font-bold text-emerald-600 dark:text-emerald-400">
            {stats.benignCount ?? 0}
          </div>
          <div className="mt-1 text-xs text-slate-500">Below decision threshold</div>
        </div>
        <div className="p-5 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800">
          <div className="text-xs font-medium uppercase tracking-wider text-slate-500">Malignant Flagged</div>
          <div className="mt-2 text-3xl font-bold text-rose-600 dark:text-rose-400">
            {stats.malignantCount ?? 0}
          </div>
          <div className="mt-1 text-xs text-slate-500">Above decision threshold</div>
        </div>
        <div className="p-5 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800">
          <div className="text-xs font-medium uppercase tracking-wider text-slate-500">ML Service Status</div>
          <div className="mt-2 flex items-center gap-2 text-lg font-semibold">
            {ml.model_loaded ? (
              <>
                <CheckCircle2 className="w-5 h-5 text-emerald-600" />
                <span>Online</span>
              </>
            ) : (
              <>
                <AlertTriangle className="w-5 h-5 text-amber-500" />
                <span>Offline</span>
              </>
            )}
          </div>
          <div className="mt-1 text-xs text-slate-500">
            {ml.model_version || 'FastAPI ML Service'}
          </div>
        </div>
      </div>

      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl p-5">
        <div className="flex items-center justify-between mb-4">
          <h2 className="font-semibold flex items-center gap-2">
            <Activity className="w-4 h-4 text-blue-600" />
            <span>Recent Predictions</span>
          </h2>
          <Link to="/history" className="text-xs font-medium text-blue-600 dark:text-blue-400 hover:underline flex items-center gap-1">
            <span>View all</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </Link>
        </div>

        {recent.length === 0 ? (
          <div className="py-10 text-center text-sm text-slate-500">
            No predictions yet. Upload a histopathology slide in Image Analysis to begin.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm text-left">
              <thead className="text-xs uppercase text-slate-500 border-b border-slate-200 dark:border-slate-800">
                <tr>
                  <th className="py-2.5 pr-4">File</th>
                  <th className="py-2.5 pr-4">Class</th>
                  <th className="py-2.5 pr-4">Confidence</th>
                  <th className="py-2.5 pr-4">Threshold</th>
                  <th className="py-2.5">Date</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {recent.map((item) => (
                  <tr key={item._id} className="hover:bg-slate-50 dark:hover:bg-slate-800/50">
                    <td className="py-3 pr-4 font-medium">
                      <Link to={`/results/${item._id}`} className="text-blue-600 dark:text-blue-400 hover:underline">
                        {item.originalFilename}
                      </Link>
                    </td>
                    <td className="py-3 pr-4">
                      <span
                        className={`px-2 py-0.5 rounded-full text-xs font-medium ${
                          item.isMalignant
                            ? 'bg-rose-50 text-rose-700 dark:bg-rose-950/60 dark:text-rose-300'
                            : 'bg-emerald-50 text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300'
                        }`}
                      >
                        {item.predictedClass}
                      </span>
                    </td>
                    <td className="py-3 pr-4">{(item.confidence * 100).toFixed(2)}%</td>
                    <td className="py-3 pr-4">{item.threshold.toFixed(2)}</td>
                    <td className="py-3 text-slate-500">
                      {new Date(item.createdAt).toLocaleDateString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
