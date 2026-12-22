import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter } from 'react-router-dom';
import { App } from './App.js';
import { initTheme } from './lib/theme.js';
import './styles/index.css';

const root = document.getElementById('root');
if (!root) throw new Error('#root element missing');

initTheme();
createRoot(root).render(
  <StrictMode>
    <BrowserRouter>
      <App />
    </BrowserRouter>
  </StrictMode>,
);
