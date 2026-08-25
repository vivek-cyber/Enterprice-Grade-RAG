import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The frontend always calls the API at a relative /api/... path, in dev and
// in production alike. In production FastAPI serves this build, so it is
// genuinely same-origin; in dev this proxy makes it same-origin too, which
// avoids preflights and a build-time base-URL branch.
//
// The target must be 127.0.0.1, not localhost: Node resolves localhost to
// ::1 first while uvicorn binds IPv4, and the symptom is ECONNREFUSED from
// the proxy while curl against the same URL works fine.
export default defineConfig({
  plugins: [react()],
  server: {
    // Bind IPv4 explicitly. Vite's default binds ::1 only, which leaves the
    // dev server unreachable at 127.0.0.1 and makes the two halves of this
    // config disagree about which loopback they mean.
    host: '127.0.0.1',
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: false,
        // A cold first request loads the embedding model and can take a
        // minute; the default proxy timeout would cut it off long before.
        timeout: 180_000,
        proxyTimeout: 180_000,
      },
    },
  },
})
