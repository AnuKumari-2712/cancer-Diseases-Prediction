import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { ThemeProvider } from './context/ThemeContext';
import { AuthProvider } from './context/AuthContext';
import ProtectedRoute from './components/ProtectedRoute';
import AppLayout from './components/AppLayout';

import LandingPage from './pages/LandingPage';
import LoginPage from './pages/LoginPage';
import SignupPage from './pages/SignupPage';
import DashboardPage from './pages/DashboardPage';
import ImageAnalysisPage from './pages/ImageAnalysisPage';
import PredictionResultsPage from './pages/PredictionResultsPage';
import GradCamPage from './pages/GradCamPage';
import PredictionHistoryPage from './pages/PredictionHistoryPage';
import ModelPerformancePage from './pages/ModelPerformancePage';
import ProfilePage from './pages/ProfilePage';
import CompareSlidesPage from './pages/CompareSlidesPage';

export default function App() {
  return (
    <ThemeProvider>
      <AuthProvider>
        <BrowserRouter>
          <Routes>
            <Route path="/" element={<LandingPage />} />
            <Route path="/login" element={<LoginPage />} />
            <Route path="/signup" element={<SignupPage />} />

            <Route
              element={
                <ProtectedRoute>
                  <AppLayout />
                </ProtectedRoute>
              }
            >
              <Route path="/dashboard" element={<DashboardPage />} />
              <Route path="/analyze" element={<ImageAnalysisPage />} />
              <Route path="/results" element={<PredictionResultsPage />} />
              <Route path="/results/:id" element={<PredictionResultsPage />} />
              <Route path="/gradcam" element={<GradCamPage />} />
              <Route path="/gradcam/:id" element={<GradCamPage />} />
              <Route path="/compare" element={<CompareSlidesPage />} />
              <Route path="/history" element={<PredictionHistoryPage />} />
              <Route path="/performance" element={<ModelPerformancePage />} />
              <Route path="/profile" element={<ProfilePage />} />
            </Route>

            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </BrowserRouter>
      </AuthProvider>
    </ThemeProvider>
  );
}
