import fs from 'node:fs'
import path from 'node:path'
import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react-swc'

function parseEnvFile(filePath: string): Record<string, string> {
  if (!fs.existsSync(filePath)) return {}
  const out: Record<string, string> = {}
  const content = fs.readFileSync(filePath, 'utf-8')
  for (const rawLine of content.split(/\r?\n/)) {
    const line = rawLine.trim()
    if (!line || line.startsWith('#')) continue
    const eq = line.indexOf('=')
    if (eq <= 0) continue
    const key = line.slice(0, eq).trim()
    let value = line.slice(eq + 1).trim()
    if (
      (value.startsWith('"') && value.endsWith('"')) ||
      (value.startsWith("'") && value.endsWith("'"))
    ) {
      value = value.slice(1, -1)
    }
    out[key] = value
  }
  return out
}

// https://vite.dev/config/
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')

  console.log('mode', mode)
  // .env_dev for vite dev (mode development); .env_prod for build + vite preview (mode production).
  if (mode === 'development') {
    Object.assign(env, parseEnvFile(path.resolve(process.cwd(), '.env_dev')))
  } else {
    Object.assign(env, parseEnvFile(path.resolve(process.cwd(), '.env_prod')))
  }
  console.log('env', env)
  const define: Record<string, string> = {}
  for (const [k, v] of Object.entries(env)) {
    if (k.startsWith('VITE_')) {
      define[`import.meta.env.${k}`] = JSON.stringify(v)
    }
  }

  return {
    plugins: [react()],
    define,
    server: {
      host: true, // ADD THIS LINE: Allows access from outside the container
      port: 5173,
      allowedHosts: [
        'sciquery-dev.apps.predicine.net',
        'pq-dev.apps.predicine.net',
        'sciquery.predicine.com',
        '172-179-241-251.sslip.io',
        '172.179.241.251',
        'localhost:5173',
        'localhost',
        '127.0.0.1'
      ],
      proxy: {
        // Proxy API requests to the Python backend
        '/api': {
          target: 'http://agentic-ai:8000',
          changeOrigin: true,
          rewrite: (path) => path.replace(/^\/api/, ''),
        },
      },
    },
    preview: {
      host: true,
      port: 5173,
      allowedHosts: [
        'sciquery-dev.apps.predicine.net',
        'pq-dev.apps.predicine.net',
        'sciquery.predicine.com',
        'pq.predicine.com',
        '172-179-241-251.sslip.io',
        '172.179.241.251',
        'localhost:5173',
        'localhost',
        '127.0.0.1'
      ],
      proxy: {
        '/api': {
          target: 'http://agentic-ai:8000',
          changeOrigin: true,
          rewrite: (path) => path.replace(/^\/api/, ''),
        },
      },
    },
  }
})
