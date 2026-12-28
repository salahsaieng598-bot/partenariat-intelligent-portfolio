import { fileURLToPath, URL } from 'node:url'

import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

const dialogueTarget =
  process.env.VITE_DIALOGUE_PROXY_TARGET ?? 'http://127.0.0.1:8000'
const docgenTarget =
  process.env.VITE_DOCGEN_PROXY_TARGET ?? 'http://127.0.0.1:8003'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      '@': fileURLToPath(new URL('./src', import.meta.url)),
    },
  },
  server: {
    host: '127.0.0.1',
    port: Number(process.env.PORT) || 5173,
    proxy: {
      '/api/docgen': {
        target: docgenTarget,
        changeOrigin: true,
      },
      '/api': {
        target: dialogueTarget,
        changeOrigin: true,
      },
      '/health': {
        target: dialogueTarget,
        changeOrigin: true,
      },
    },
  },
  preview: {
    host: '127.0.0.1',
    port: 4173,
  },
})
