import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The frontend calls the backend directly (VITE_API_BASE_URL). The backend allows
// this dev origin through CORS, so no dev proxy is needed.
export default defineConfig({
  plugins: [react()],
  server: { port: 5173 },
})
