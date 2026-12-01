const axios = require('axios');
const FormData = require('form-data');

function getMlBaseUrl() {
  return (process.env.ML_SERVICE_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '');
}

async function getHealth() {
  const { data } = await axios.get(`${getMlBaseUrl()}/health`, { timeout: 5000 });
  return data;
}

async function getModelInfo() {
  const { data } = await axios.get(`${getMlBaseUrl()}/model-info`, { timeout: 10000 });
  return data;
}

async function getAnalytics() {
  const { data } = await axios.get(`${getMlBaseUrl()}/analytics`, { timeout: 30000 });
  return data;
}

async function getSamples() {
  const { data } = await axios.get(`${getMlBaseUrl()}/samples`, { timeout: 5000 });
  return data;
}

async function getSampleImage(category, filename) {
  const resp = await axios.get(
    `${getMlBaseUrl()}/samples/${encodeURIComponent(category)}/${encodeURIComponent(filename)}`,
    { responseType: 'arraybuffer', timeout: 10000 }
  );
  return Buffer.from(resp.data);
}

async function predictSlide({ buffer, filename, mimetype, threshold, includeGradcam = true }) {
  const form = new FormData();
  form.append('file', buffer, { filename, contentType: mimetype || 'image/png' });
  form.append('include_gradcam', includeGradcam ? 'true' : 'false');
  if (threshold !== undefined && threshold !== null && threshold !== '') {
    form.append('threshold', String(threshold));
  }

  try {
    const { data } = await axios.post(`${getMlBaseUrl()}/predict`, form, {
      headers: form.getHeaders(),
      timeout: 60000,
      maxContentLength: Infinity,
      maxBodyLength: Infinity,
    });
    return data;
  } catch (err) {
    if (err.response) {
      const e = new Error(err.response.data?.detail || 'ML service rejected the request.');
      e.statusCode = err.response.status;
      throw e;
    }
    const e = new Error('ML service is unavailable. Make sure Python FastAPI is running.');
    e.statusCode = 503;
    throw e;
  }
}

module.exports = {
  getHealth,
  getModelInfo,
  getAnalytics,
  getSamples,
  getSampleImage,
  predictSlide,
};
