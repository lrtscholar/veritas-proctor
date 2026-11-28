import React from 'react';
import ReactDOM from 'react-dom/client';
import './styles/tokens.css';
import './styles/global.css';
import App from './App.jsx';

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);

// Register PWA Service Worker strictly in production (never interferes with Vite HMR or throws in headless/sandboxed browsers)
if (
  import.meta.env.PROD &&
  typeof window !== 'undefined' &&
  typeof navigator !== 'undefined' &&
  'serviceWorker' in navigator &&
  typeof navigator.serviceWorker?.register === 'function'
) {
  window.addEventListener('load', () => {
    try {
      navigator.serviceWorker.register('/sw.js', { scope: '/' }).catch(() => {
        // Non-fatal in headless browsers, restricted WebViews, or non-HTTPS origins
      });
    } catch {
      // Ignore synchronous security errors in sandboxed iframes
    }
  });
}
