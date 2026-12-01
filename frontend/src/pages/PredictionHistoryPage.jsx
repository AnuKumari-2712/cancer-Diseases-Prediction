import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { Trash2, Eye, FileCheck2 } from 'lucide-react';
import api from '../api/client';

export default function PredictionHistoryPage() {
  const [items, setItems] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const loadHistory = () => {
    setLoading(true);
    api
      .get('/predictions/history')
      .then((res) => setItems(res.data.predictions || []))
      .catch((err) => setError(err.response?.data?.error || 'Failed to load history.'))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    loadHistory();
  }, []);

  const handleDelete = async (id) => {
    try {
      await api.delete(`/predictions/${id}`);
      setItems((prev) => prev.filter((item) => item._id !== id));
    } catch (err) {
      setError(err.response?.data?.error || 'Failed to delete prediction.');
    }
  };

  if (loading) return <div className="text-sm text-slate-500">Loading prediction history...</div>;

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Prediction History</h1>
          <p className="text-sm text-slate-500 dark:text-slate-400">
            Private to your account. Images are stored securely and never exposed publicly.
          </p>
        </div>
        <Link
          to="/analyze"
          className="px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-700 text-white text-sm font-medium"
        >
          Analyze New Slide
        </Link>
      </div>

      {error && (
        <div className="p-3 rounded-lg bg-red-50 dark:bg-red-950/40 text-sm text-red-700 dark:text-red-300">
          {error}
        </div>
      )}

      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-xl overflow-hidden">
        {items.length === 0 ? (
          <div className="p-10 text-center text-sm text-slate-500">
            Your prediction history is empty.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm text-left">
              <thead className="text-xs uppercase text-slate-500 bg-slate-50 dark:bg-slate-800/60 border-b border-slate-200 dark:border-slate-800">
                <tr>
                  <th className="py-3 px-4">Slide</th>
                  <th className="py-3 px-4">Prediction</th>
                  <th className="py-3 px-4">Confidence</th>
                  <th className="py-3 px-4">Threshold</th>
                  <th className="py-3 px-4">Model</th>
                  <th className="py-3 px-4">Date</th>
                  <th className="py-3 px-4 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {items.map((item) => (
                  <tr key={item._id} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                    <td className="py-3 px-4 font-medium">{item.originalFilename}</td>
                    <td className="py-3 px-4">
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
                    <td className="py-3 px-4">{(item.confidence * 100).toFixed(2)}%</td>
                    <td className="py-3 px-4">{item.threshold.toFixed(2)}</td>
                    <td className="py-3 px-4 text-xs text-slate-500">{item.modelVersion}</td>
                    <td className="py-3 px-4 text-xs text-slate-500">
                      {new Date(item.createdAt).toLocaleString()}
                    </td>
                    <td className="py-3 px-4 text-right space-x-2">
                      <Link
                        to={`/results/${item._id}`}
                        className="inline-flex items-center p-1.5 rounded-md hover:bg-slate-100 dark:hover:bg-slate-800 text-blue-600"
                        title="View result"
                      >
                        <FileCheck2 className="w-4 h-4" />
                      </Link>
                      <Link
                        to={`/gradcam/${item._id}`}
                        className="inline-flex items-center p-1.5 rounded-md hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-600 dark:text-slate-300"
                        title="View Grad-CAM"
                      >
                        <Eye className="w-4 h-4" />
                      </Link>
                      <button
                        onClick={() => handleDelete(item._id)}
                        className="inline-flex items-center p-1.5 rounded-md hover:bg-red-50 dark:hover:bg-red-950/50 text-rose-600"
                        title="Delete"
                      >
                        <Trash2 className="w-4 h-4" />
                      </button>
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
