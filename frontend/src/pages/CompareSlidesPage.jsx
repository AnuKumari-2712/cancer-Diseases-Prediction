import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { GitCompare, ArrowRight } from 'lucide-react';
import api, { fetchProtectedImageUrl } from '../api/client';

function SlidePanel({ title, item, images }) {
  if (!item) return null;
  return (
    <div className="p-5 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-4">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">{title}</span>
        <span
          className={`px-2.5 py-0.5 rounded-full text-xs font-semibold ${
            item.isMalignant
              ? 'bg-rose-50 text-rose-700 dark:bg-rose-950/60 dark:text-rose-300'
              : 'bg-emerald-50 text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300'
          }`}
        >
          {item.predictedClass} ({(item.confidence * 100).toFixed(2)}%)
        </span>
      </div>

      <p className="text-sm font-medium truncate" title={item.originalFilename}>
        {item.originalFilename}
      </p>

      <div className="grid grid-cols-2 gap-3">
        <div>
          <p className="text-[11px] text-slate-500 mb-1">Original Slide</p>
          {images?.original ? (
            <img
              src={images.original}
              alt="Original slide"
              className="w-full h-40 object-cover rounded-lg border border-slate-200 dark:border-slate-800"
            />
          ) : (
            <div className="h-40 rounded-lg bg-slate-100 dark:bg-slate-800 flex items-center justify-center text-xs text-slate-400">
              Loading...
            </div>
          )}
        </div>
        <div>
          <p className="text-[11px] text-slate-500 mb-1">Grad-CAM Overlay</p>
          {images?.overlay ? (
            <img
              src={images.overlay}
              alt="Grad-CAM overlay"
              className="w-full h-40 object-cover rounded-lg border border-slate-200 dark:border-slate-800"
            />
          ) : (
            <div className="h-40 rounded-lg bg-slate-100 dark:bg-slate-800 flex items-center justify-center text-xs text-slate-400">
              Unavailable
            </div>
          )}
        </div>
      </div>

      <div className="space-y-2 text-xs pt-2 border-t border-slate-200 dark:border-slate-800">
        <div className="flex justify-between">
          <span className="text-slate-500">Malignant Score</span>
          <span className="font-semibold text-rose-600 dark:text-rose-400">
            {(item.malignantProbability * 100).toFixed(2)}%
          </span>
        </div>
        <div className="flex justify-between">
          <span className="text-slate-500">Benign Score</span>
          <span className="font-semibold text-emerald-600 dark:text-emerald-400">
            {(item.benignProbability * 100).toFixed(2)}%
          </span>
        </div>
        <div className="flex justify-between">
          <span className="text-slate-500">Decision Threshold</span>
          <span className="font-medium">{item.threshold.toFixed(2)}</span>
        </div>
        <div className="flex justify-between">
          <span className="text-slate-500">Risk Category</span>
          <span className="font-medium text-right">{item.riskLevel}</span>
        </div>
      </div>
    </div>
  );
}

export default function CompareSlidesPage() {
  const [history, setHistory] = useState([]);
  const [idA, setIdA] = useState('');
  const [idB, setIdB] = useState('');
  const [imgsA, setImgsA] = useState({});
  const [imgsB, setImgsB] = useState({});
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    api
      .get('/predictions/history?limit=50')
      .then((res) => {
        const list = res.data.predictions || [];
        setHistory(list);
        if (list.length >= 2) {
          setIdA(list[0]._id);
          // Try picking a different class for Slide B if available
          const diff = list.find((p) => p.isMalignant !== list[0].isMalignant);
          setIdB((diff || list[1])._id);
        } else if (list.length === 1) {
          setIdA(list[0]._id);
        }
      })
      .catch((err) => setError(err.response?.data?.error || 'Failed to load prediction history.'))
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    let active = true;
    if (!idA) return;
    Promise.all([
      fetchProtectedImageUrl(idA, 'original').catch(() => ''),
      fetchProtectedImageUrl(idA, 'overlay').catch(() => ''),
    ]).then(([original, overlay]) => {
      if (active) setImgsA({ original, overlay });
    });
    return () => {
      active = false;
    };
  }, [idA]);

  useEffect(() => {
    let active = true;
    if (!idB) return;
    Promise.all([
      fetchProtectedImageUrl(idB, 'original').catch(() => ''),
      fetchProtectedImageUrl(idB, 'overlay').catch(() => ''),
    ]).then(([original, overlay]) => {
      if (active) setImgsB({ original, overlay });
    });
    return () => {
      active = false;
    };
  }, [idB]);

  if (loading) return <div className="text-sm text-slate-500">Loading slides for comparison...</div>;
  if (error) return <div className="p-4 rounded-xl bg-red-50 dark:bg-red-950/40 text-sm text-red-700 dark:text-red-300">{error}</div>;

  if (history.length < 2) {
    return (
      <div className="p-8 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 text-center space-y-3">
        <GitCompare className="w-8 h-8 text-slate-400 mx-auto" />
        <h1 className="text-lg font-semibold">Need at least 2 analyzed slides to compare</h1>
        <p className="text-sm text-slate-500">
          You currently have {history.length} saved prediction(s). Analyze one more slide to compare side-by-side.
        </p>
        <Link
          to="/analyze"
          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-blue-600 text-white text-sm font-medium"
        >
          <span>Analyze a Slide</span>
          <ArrowRight className="w-4 h-4" />
        </Link>
      </div>
    );
  }

  const itemA = history.find((h) => h._id === idA);
  const itemB = history.find((h) => h._id === idB);
  const scoreDiff =
    itemA && itemB ? Math.abs(itemA.malignantProbability - itemB.malignantProbability) * 100 : 0;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Slide-by-Slide Comparison</h1>
        <p className="text-sm text-slate-500 dark:text-slate-400">
          Compare two analyzed slides side-by-side to inspect confidence scores and Grad-CAM attention.
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div>
          <label className="block text-xs font-medium text-slate-500 mb-1">Slide A</label>
          <select
            value={idA}
            onChange={(e) => setIdA(e.target.value)}
            className="w-full px-3.5 py-2.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-sm"
          >
            {history.map((h) => (
              <option key={h._id} value={h._id}>
                {h.predictedClass.toUpperCase()} ({(h.confidence * 100).toFixed(1)}%) — {h.originalFilename}
              </option>
            ))}
          </select>
        </div>
        <div>
          <label className="block text-xs font-medium text-slate-500 mb-1">Slide B</label>
          <select
            value={idB}
            onChange={(e) => setIdB(e.target.value)}
            className="w-full px-3.5 py-2.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-sm"
          >
            {history.map((h) => (
              <option key={h._id} value={h._id}>
                {h.predictedClass.toUpperCase()} ({(h.confidence * 100).toFixed(1)}%) — {h.originalFilename}
              </option>
            ))}
          </select>
        </div>
      </div>

      {itemA && itemB && (
        <div className="p-4 rounded-xl bg-slate-100 dark:bg-slate-900 border border-slate-200 dark:border-slate-800 text-sm flex flex-wrap items-center justify-between gap-2">
          <span>
            <strong>Malignant Score Gap:</strong> {scoreDiff.toFixed(2)} percentage points
          </span>
          <span className="text-xs text-slate-500">
            {itemA.predictedClass === itemB.predictedClass
              ? `Both slides classified as ${itemA.predictedClass}`
              : `Slide A is ${itemA.predictedClass} vs Slide B is ${itemB.predictedClass}`}
          </span>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <SlidePanel title="Slide A" item={itemA} images={imgsA} />
        <SlidePanel title="Slide B" item={itemB} images={imgsB} />
      </div>
    </div>
  );
}
