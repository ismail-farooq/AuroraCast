import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// vite config, just the react plugin (https://vite.dev/config/)
export default defineConfig({
  plugins: [react()],
})
