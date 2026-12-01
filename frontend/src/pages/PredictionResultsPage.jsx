import { useEffect, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { Eye, ArrowLeft, FileDown } from 'lucide-react';
import { jsPDF } from 'jspdf';
import api, { fetchProtectedImageUrl } from '../api/client';

async function blobUrlToDataUrl(blobUrl) {
  if (!blobUrl) return null;
  const resp = await fetch(blobUrl);
  const blob = await resp.blob();
  return new Promise((resolve) => {
    const reader = new FileReader();
    reader.onloadend = () => resolve(reader.result);
    reader.readAsDataURL(blob);
  });
}

export default function PredictionResultsPage() {
  const { id } = useParams();
  const [prediction, setPrediction] = useState(null);
  const [origUrl, setOrigUrl] = useState('');
  const [overlayUrl, setOverlayUrl] = useState('');
  const [loading, setLoading] = useState(true);
  const [exporting, setExporting] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    let active = true;
    async function load() {
      setLoading(true);
      setError('');
      try {
        let targetId = id;
        let pred = null;

        if (!targetId) {
          const histRes = await api.get('/predictions/history?limit=1');
          pred = histRes.data.predictions?.[0] || null;
          targetId = pred?._id;
        } else {
          const res = await api.get(`/predictions/${targetId}`);
          pred = res.data.prediction;
        }

        if (!pred) {
          if (active) setPrediction(null);
          return;
        }

        if (active) setPrediction(pred);

        const [oUrl, gUrl] = await Promise.all([
          fetchProtectedImageUrl(pred._id, 'original').catch(() => ''),
          pred.gradcamRef ? fetchProtectedImageUrl(pred._id, 'overlay').catch(() => '') : Promise.resolve(''),
        ]);
        if (active) {
          setOrigUrl(oUrl);
          setOverlayUrl(gUrl);
        }
      } catch (err) {
        if (active) setError(err.response?.data?.error || 'Could not load prediction result.');
      } finally {
        if (active) setLoading(false);
      }
    }
    load();
    return () => {
      active = false;
    };
  }, [id]);

  const handleDownloadPdf = async () => {
    if (!prediction) return;
    setExporting(true);
    try {
      const doc = new jsPDF({ unit: 'pt', format: 'a4' });
      const pageW = doc.internal.pageSize.getWidth();

      // Header bar
      doc.setFillColor(37, 99, 235);
      doc.rect(0, 0, pageW, 64, 'F');
      doc.setTextColor(255, 255, 255);
      doc.setFontSize(18);
      doc.setFont('helvetica', 'bold');
      doc.text('HistopathAI — Slide Classification Report', 40, 38);

      doc.setTextColor(15, 23, 42);
      doc.setFontSize(10);
      doc.setFont('helvetica', 'normal');
      doc.text(`Generated: ${new Date().toLocaleString()}`, 40, 88);

      // Classification summary box
      const isMal = prediction.isMalignant;
      doc.setFillColor(isMal ? 254 : 236, isMal ? 242 : 253, isMal ? 242 : 245);
      doc.setDrawColor(isMal ? 239 : 16, isMal ? 68 : 185, isMal ? 68 : 129);
      doc.roundedRect(40, 105, pageW - 80, 74, 6, 6, 'FD');

      doc.setFontSize(11);
      doc.setTextColor(100, 116, 139);
      doc.text('CLASSIFICATION OUTPUT', 56, 126);

      doc.setFontSize(20);
      doc.setFont('helvetica', 'bold');
      doc.setTextColor(isMal ? 185 : 4, isMal ? 28 : 120, isMal ? 28 : 87);
      doc.text(`${prediction.predictedClass} (${(prediction.confidence * 100).toFixed(2)}% Confidence)`, 56, 152);

      doc.setFontSize(10);
      doc.setFont('helvetica', 'normal');
      doc.setTextColor(51, 65, 85);
      doc.text(`Decision Threshold: ${prediction.threshold.toFixed(2)}  |  ${prediction.riskLevel || ''}`, 56, 169);

      // Metadata & Score breakdown
      let y = 208;
      doc.setFontSize(13);
      doc.setFont('helvetica', 'bold');
      doc.setTextColor(15, 23, 42);
      doc.text('Score Breakdown & Slide Details', 40, y);

      y += 20;
      doc.setFontSize(10.5);
      doc.setFont('helvetica', 'normal');
      const rows = [
        ['Filename', prediction.originalFilename],
        ['Malignant Score', `${(prediction.malignantProbability * 100).toFixed(2)}%`],
        ['Benign Score', `${(prediction.benignProbability * 100).toFixed(2)}%`],
        ['Decision Threshold', prediction.threshold.toFixed(2)],
        ['Model Architecture', prediction.modelVersion],
        ['Image Dimensions', prediction.dimensions || 'N/A'],
        ['Analyzed At', new Date(prediction.createdAt).toLocaleString()],
      ];
      rows.forEach(([k, v]) => {
        doc.setFont('helvetica', 'bold');
        doc.text(`${k}:`, 40, y);
        doc.setFont('helvetica', 'normal');
        doc.text(String(v), 175, y);
        y += 20;
      });

      // Embed Original Slide + Grad-CAM Overlay
      const [origData, overlayData] = await Promise.all([
        blobUrlToDataUrl(origUrl).catch(() => null),
        blobUrlToDataUrl(overlayUrl).catch(() => null),
      ]);

      if (origData || overlayData) {
        y += 14;
        doc.setFontSize(13);
        doc.setFont('helvetica', 'bold');
        doc.text('Slide & Grad-CAM Visualization', 40, y);
        y += 14;

        const imgW = (pageW - 100) / 2;
        const imgH = 170;
        if (origData) {
          doc.setFontSize(9.5);
          doc.setFont('helvetica', 'normal');
          doc.text('Original Biopsy Slide', 40, y + 10);
          doc.addImage(origData, 'PNG', 40, y + 18, imgW, imgH);
        }
        if (overlayData) {
          doc.setFontSize(9.5);
          doc.setFont('helvetica', 'normal');
          doc.text('Grad-CAM Attention Overlay', 40 + imgW + 20, y + 10);
          doc.addImage(overlayData, 'PNG', 40 + imgW + 20, y + 18, imgW, imgH);
        }
      }

      const safeName = (prediction.originalFilename || 'slide').replace(/\.[^/.]+$/, '');
      doc.save(`HistopathAI-${safeName}-Report.pdf`);
    } finally {
      setExporting(false);
    }
  };

  if (loading) {
    return <div className="text-sm text-slate-500">Loading prediction result...</div>;
  }

  if (error) {
    return (
      <div className="p-4 rounded-xl bg-red-50 dark:bg-red-950/40 border border-red-200 dark:border-red-900 text-sm text-red-700 dark:text-red-300">
        {error}
      </div>
    );
  }

  if (!prediction) {
    return (
      <div className="p-8 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 text-center space-y-3">
        <p className="text-sm text-slate-500">No prediction results available yet.</p>
        <Link
          to="/analyze"
          className="inline-block px-4 py-2 rounded-lg bg-blue-600 text-white text-sm font-medium"
        >
          Analyze a Slide
        </Link>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <Link to="/history" className="text-xs text-blue-600 dark:text-blue-400 hover:underline inline-flex items-center gap-1">
            <ArrowLeft className="w-3.5 h-3.5" />
            <span>Back to History</span>
          </Link>
          <h1 className="mt-1 text-2xl font-bold tracking-tight">Prediction Result</h1>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={exporting}
            onClick={handleDownloadPdf}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg border border-slate-300 dark:border-slate-700 text-xs font-medium hover:bg-slate-100 dark:hover:bg-slate-800 disabled:opacity-60"
          >
            <FileDown className="w-4 h-4" />
            <span>{exporting ? 'Generating PDF...' : 'Download PDF Report'}</span>
          </button>
          <Link
            to={`/gradcam/${prediction._id}`}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-700 text-white text-xs font-medium"
          >
            <Eye className="w-4 h-4" />
            <span>Full Grad-CAM</span>
          </Link>
        </div>
      </div>

      <div
        className={`p-5 rounded-xl border-l-4 ${
          prediction.isMalignant
            ? 'bg-rose-50/70 dark:bg-rose-950/30 border-rose-500 border border-rose-200 dark:border-rose-900'
            : 'bg-emerald-50/70 dark:bg-emerald-950/30 border-emerald-500 border border-emerald-200 dark:border-emerald-900'
        }`}
      >
        <div className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
          Classification Output
        </div>
        <div className="mt-1 text-2xl font-bold">{prediction.predictedClass}</div>
        <div className="mt-1 text-sm text-slate-600 dark:text-slate-300">
          Model Confidence: <strong>{(prediction.confidence * 100).toFixed(2)}%</strong> · Decision Threshold:{' '}
          <strong>{prediction.threshold.toFixed(2)}</strong> · {prediction.riskLevel}
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="p-5 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-3">
          <h2 className="font-semibold">Score Breakdown</h2>
          <div className="space-y-3 text-sm">
            <div>
              <div className="flex justify-between mb-1">
                <span>Malignant Score</span>
                <span className="font-semibold">{(prediction.malignantProbability * 100).toFixed(2)}%</span>
              </div>
              <div className="w-full h-2.5 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                <div
                  className="h-full bg-rose-500"
                  style={{ width: `${(prediction.malignantProbability * 100).toFixed(1)}%` }}
                />
              </div>
            </div>
            <div>
              <div className="flex justify-between mb-1">
                <span>Benign Score</span>
                <span className="font-semibold">{(prediction.benignProbability * 100).toFixed(2)}%</span>
              </div>
              <div className="w-full h-2.5 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                <div
                  className="h-full bg-emerald-500"
                  style={{ width: `${(prediction.benignProbability * 100).toFixed(1)}%` }}
                />
              </div>
            </div>
          </div>

          <div className="pt-3 border-t border-slate-200 dark:border-slate-800 text-xs text-slate-500 dark:text-slate-400 space-y-1">
            <p><strong>Filename:</strong> {prediction.originalFilename}</p>
            <p><strong>Model Version:</strong> {prediction.modelVersion}</p>
            <p><strong>Dimensions:</strong> {prediction.dimensions || 'N/A'}</p>
          </div>
        </div>

        <div className="p-5 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-3">
          <h2 className="font-semibold">Slide &amp; Grad-CAM Preview</h2>
          <div className="grid grid-cols-2 gap-3">
            <div>
              <p className="text-xs text-slate-500 mb-1">Original Slide</p>
              {origUrl ? (
                <img src={origUrl} alt="Original slide" className="rounded-lg border border-slate-200 dark:border-slate-800 w-full h-44 object-cover" />
              ) : (
                <div className="h-44 rounded-lg bg-slate-100 dark:bg-slate-800 flex items-center justify-center text-xs text-slate-400">
                  Unavailable
                </div>
              )}
            </div>
            <div>
              <p className="text-xs text-slate-500 mb-1">Grad-CAM Overlay</p>
              {overlayUrl ? (
                <img src={overlayUrl} alt="Grad-CAM overlay" className="rounded-lg border border-slate-200 dark:border-slate-800 w-full h-44 object-cover" />
              ) : (
                <div className="h-44 rounded-lg bg-slate-100 dark:bg-slate-800 flex items-center justify-center text-xs text-slate-400">
                  Unavailable
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
