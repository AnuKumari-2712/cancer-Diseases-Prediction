import axios from 'axios';

const API_URL = (import.meta.env.VITE_API_URL || 'http://localhost:5000/api').replace(/\/+$/, '');

const api = axios.create({
  baseURL: API_URL,
  timeout: 60000,
});

api.interceptors.request.use((config) => {
  const token = localStorage.getItem('hp_token');
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

// Helper to fetch private owner-only prediction images with JWT header
export async function fetchProtectedImageUrl(predictionId, type) {
  const resp = await api.get(`/predictions/${predictionId}/image/${type}`, {
    responseType: 'blob',
  });
  return URL.createObjectURL(resp.data);
}

export default api;
