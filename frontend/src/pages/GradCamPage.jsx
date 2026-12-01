import { useEffect, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import api, { fetchProtectedImageUrl } from '../api/client';

export default function GradCamPage() {
  const { id } = useParams();
  const [prediction, setPrediction] = useState(null);
  const [images, setImages] = useState({ original: '', heatmap: '', overlay: '' });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    let active = true;
    async function load() {
      setLoading(true);
      setError('');
      try {
        let pred = null;
        if (id) {
          const res = await api.get(`/predictions/${id}`);
          pred = res.data.prediction;
        } else {
          const res = await api.get('/predictions/history?limit=1');
          pred = res.data.predictions?.[0] || null;
        }
        if (!pred) {
          if (active) setPrediction(null);
          return;
        }
        if (active) setPrediction(pred);

        const [orig, heat, over] = await Promise.all([
          fetchProtectedImageUrl(pred._id, 'original').catch(() => ''),
          pred.heatmapRef ? fetchProtectedImageUrl(pred._id, 'heatmap').catch(() => '') : Promise.resolve(''),
          pred.gradcamRef ? fetchProtectedImageUrl(pred._id, 'overlay').catch(() => '') : Promise.resolve(''),
        ]);
        if (active) setImages({ original: orig, heatmap: heat, overlay: over });
      } catch (err) {
        if (active) setError(err.response?.data?.error || 'Failed to load Grad-CAM artifacts.');
      } finally {
        if (active) setLoading(false);
      }
    }
    load();
    return () => {
      active = false;
    };
  }, [id]);

  if (loading) return <div className="text-sm text-slate-500">Loading Grad-CAM visualization...</div>;
  if (error) return <div className="p-4 rounded-xl bg-red-50 dark:bg-red-950/40 text-sm text-red-700 dark:text-red-300">{error}</div>;

  if (!prediction) {
    return (
      <div className="p-8 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 text-center space-y-3">
        <p className="text-sm text-slate-500">No analyzed slides found for Grad-CAM visualization.</p>
        <Link to="/analyze" className="inline-block px-4 py-2 rounded-lg bg-blue-600 text-white text-sm font-medium">
          Upload a Slide
        </Link>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Grad-CAM Explainability</h1>
        <p className="text-sm text-slate-500 dark:text-slate-400">
          Spatial gradient attribution from the final convolutional layer for <strong>{prediction.originalFilename}</strong>.
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
        {[
          { title: '1. Original Biopsy Slide', src: images.original, cap: `Class: ${prediction.predictedClass}` },
          { title: '2. Grad-CAM Heatmap', src: images.heatmap, cap: 'JET activation intensity' },
          { title: '3. Superimposed Overlay', src: images.overlay, cap: `Confidence: ${(prediction.confidence * 100).toFixed(2)}%` },
        ].map((panel) => (
          <div
            key={panel.title}
            className="p-4 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-2"
          >
            <h2 className="text-sm font-semibold">{panel.title}</h2>
            {panel.src ? (
              <img src={panel.src} alt={panel.title} className="w-full h-64 object-contain rounded-lg bg-slate-100 dark:bg-slate-950" />
            ) : (
              <div className="h-64 rounded-lg bg-slate-100 dark:bg-slate-800 flex items-center justify-center text-xs text-slate-400">
                Not available
              </div>
            )}
            <p className="text-xs text-slate-500">{panel.cap}</p>
          </div>
        ))}
      </div>

      <div className="p-5 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 text-sm text-slate-600 dark:text-slate-300 space-y-1.5">
        <p><strong>Interpretation Guide:</strong></p>
        <p>&bull; <strong>Red / Yellow regions</strong> indicate higher positive gradient weight on the final convolutional feature maps.</p>
        <p>&bull; <strong>Blue / Cyan regions</strong> contributed minimally to the predicted score.</p>
      </div>
    </div>
  );
}
