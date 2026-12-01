import { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { UploadCloud, Sliders, Loader2, FolderOpen } from 'lucide-react';
import api from '../api/client';

export default function ImageAnalysisPage() {
  const navigate = useNavigate();
  const [sourceMode, setSourceMode] = useState('upload');
  const [samples, setSamples] = useState([]);
  const [selectedSample, setSelectedSample] = useState('');
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState('');
  const [threshold, setThreshold] = useState(0.8);
  const [loading, setLoading] = useState(false);
  const [loadingSample, setLoadingSample] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    api
      .get('/dashboard/samples')
      .then((res) => setSamples(res.data.samples || []))
      .catch(() => {});
  }, []);

  const handleFileChange = (e) => {
    const selected = e.target.files?.[0];
    setError('');
    if (!selected) return;
    setFile(selected);
    setPreviewUrl(URL.createObjectURL(selected));
  };

  const handleSampleSelect = async (value) => {
    setSelectedSample(value);
    setError('');
    if (!value) return;
    const [category, filename] = value.split('::');
    setLoadingSample(true);
    try {
      const resp = await api.get(`/dashboard/samples/${category}/${encodeURIComponent(filename)}`, {
        responseType: 'blob',
      });
      const sampleFile = new File([resp.data], filename, { type: 'image/png' });
      setFile(sampleFile);
      setPreviewUrl(URL.createObjectURL(resp.data));
    } catch (err) {
      setError('Could not load sample slide from dataset.');
    } finally {
      setLoadingSample(false);
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!file) {
      setError('Please select or upload a histopathology image file first.');
      return;
    }

    setLoading(true);
    setError('');
    try {
      const formData = new FormData();
      formData.append('image', file);
      formData.append('threshold', String(threshold));

      const res = await api.post('/predictions', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });

      sessionStorage.setItem('hp_last_result', JSON.stringify(res.data));
      navigate(`/results/${res.data.prediction._id}`);
    } catch (err) {
      setError(err.response?.data?.error || 'Inference failed. Check that FastAPI and Node backends are running.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Histopathology Image Analysis</h1>
        <p className="text-sm text-slate-500 dark:text-slate-400">
          Upload a slide from your computer or pick a BreaKHis dataset sample to run CNN inference and Grad-CAM.
        </p>
      </div>

      {error && (
        <div className="p-4 rounded-xl bg-red-50 dark:bg-red-950/40 border border-red-200 dark:border-red-900 text-sm text-red-700 dark:text-red-300">
          {error}
        </div>
      )}

      <form onSubmit={handleSubmit} className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 space-y-4">
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <h2 className="font-semibold">1. Select Biopsy Slide</h2>
            <div className="inline-flex rounded-lg border border-slate-200 dark:border-slate-700 p-0.5 text-xs">
              <button
                type="button"
                onClick={() => setSourceMode('upload')}
                className={`px-3 py-1.5 rounded-md font-medium ${
                  sourceMode === 'upload'
                    ? 'bg-blue-600 text-white'
                    : 'text-slate-600 dark:text-slate-300'
                }`}
              >
                Upload File
              </button>
              <button
                type="button"
                onClick={() => setSourceMode('sample')}
                className={`px-3 py-1.5 rounded-md font-medium ${
                  sourceMode === 'sample'
                    ? 'bg-blue-600 text-white'
                    : 'text-slate-600 dark:text-slate-300'
                }`}
              >
                Dataset Samples
              </button>
            </div>
          </div>

          {sourceMode === 'upload' ? (
            <label className="flex flex-col items-center justify-center border-2 border-dashed border-slate-300 dark:border-slate-700 rounded-xl p-8 cursor-pointer hover:border-blue-500 transition-colors">
              <UploadCloud className="w-8 h-8 text-slate-400 mb-2" />
              <span className="text-sm font-medium text-slate-700 dark:text-slate-200">
                {file ? file.name : 'Click to choose an image file'}
              </span>
              <span className="text-xs text-slate-500 mt-1">
                PNG, JPG, JPEG, TIF, TIFF, BMP (max 10 MB)
              </span>
              <input
                type="file"
                accept=".png,.jpg,.jpeg,.tif,.tiff,.bmp"
                onChange={handleFileChange}
                className="hidden"
              />
            </label>
          ) : (
            <div className="space-y-2">
              <label className="block text-xs font-medium text-slate-500 flex items-center gap-1.5">
                <FolderOpen className="w-3.5 h-3.5" />
                <span>Pick a BreaKHis slide from dataset/</span>
              </label>
              <select
                value={selectedSample}
                onChange={(e) => handleSampleSelect(e.target.value)}
                className="w-full px-3.5 py-2.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800 text-sm"
              >
                <option value="">-- Choose a sample slide --</option>
                {samples.map((s) => (
                  <option key={`${s.category}-${s.filename}`} value={`${s.category}::${s.filename}`}>
                    {s.category.toUpperCase()} — {s.filename}
                  </option>
                ))}
              </select>
              {loadingSample && <p className="text-xs text-slate-500">Loading sample preview...</p>}
            </div>
          )}

          {previewUrl && (
            <div className="rounded-xl overflow-hidden border border-slate-200 dark:border-slate-800">
              <img src={previewUrl} alt="Slide preview" className="w-full max-h-72 object-contain bg-slate-100 dark:bg-slate-950" />
            </div>
          )}
        </div>

        <div className="p-6 rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 flex flex-col justify-between space-y-6">
          <div className="space-y-4">
            <h2 className="font-semibold flex items-center gap-2">
              <Sliders className="w-4 h-4 text-blue-600" />
              <span>2. Inference Configuration</span>
            </h2>

            <div>
              <div className="flex justify-between text-sm mb-2">
                <span>Decision Threshold (Youden&apos;s J default: 0.80)</span>
                <span className="font-semibold">{threshold.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min="0.10"
                max="0.90"
                step="0.05"
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                className="w-full accent-blue-600"
              />
              <p className="mt-2 text-xs text-slate-500 dark:text-slate-400">
                Lower thresholds increase sensitivity (fewer missed malignant cases); higher thresholds increase specificity.
              </p>
            </div>

            <div className="p-4 rounded-lg bg-slate-50 dark:bg-slate-800/60 text-xs text-slate-600 dark:text-slate-300 space-y-1">
              <p><strong>Preprocessing:</strong> RGB conversion, Lanczos resize to 160&times;160, [0, 1] normalization</p>
              <p><strong>Model:</strong> ImprovedHistoCNN_v2_Scratch (trained from scratch)</p>
              <p><strong>Explainability:</strong> Grad-CAM heatmap + overlay generated automatically</p>
            </div>
          </div>

          <button
            type="submit"
            disabled={loading || !file}
            className="w-full py-3 rounded-lg bg-blue-600 hover:bg-blue-700 disabled:opacity-50 text-white text-sm font-semibold inline-flex items-center justify-center gap-2"
          >
            {loading && <Loader2 className="w-4 h-4 animate-spin" />}
            <span>{loading ? 'Running CNN & Grad-CAM...' : 'Run Classification'}</span>
          </button>
        </div>
      </form>
    </div>
  );
}
