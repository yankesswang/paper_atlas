import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// dev 時把 /api 與 /figs 代理到 FastAPI(預設 8777),避免 CORS 與硬編 host。
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': { target: 'http://127.0.0.1:8777', changeOrigin: true, xfwd: true },
      '/figs': { target: 'http://127.0.0.1:8777', changeOrigin: true },
    },
  },
})
