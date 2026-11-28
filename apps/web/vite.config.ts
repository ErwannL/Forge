import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

// In development the API is proxied so the session cookie stays same-origin.
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { '/v1': 'http://localhost:3000' } },
});
