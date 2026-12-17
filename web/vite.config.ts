import adapter from '@sveltejs/adapter-static';
import { sveltekit } from '@sveltejs/kit/vite';
import { vitePreprocess } from '@sveltejs/vite-plugin-svelte';
import { defineConfig, type Plugin } from 'vite';
import { execFileSync } from 'node:child_process';
import { resolve } from 'node:path';
import { createMemoryFeedbackKv, handleFeedbackRequest } from './src/lib/og/feedback-api';
import { createMemoryR2Bucket, handleSessionApiRequest } from './src/lib/og/session-api';
import { generateLlmsTxt } from './src/lib/engine/llms-txt';

/**
 * Local `vite dev` middleware for `/api/feedback` backed by an in-memory KV store
 * so the Feedback popover works end-to-end during local development without wrangler.
 */
function devFeedbackApiPlugin(): Plugin {
  const devKv = createMemoryFeedbackKv();
  return {
    name: 'dev-feedback-api',
    configureServer(server) {
      server.middlewares.use('/api/feedback', (req, res) => {
        void (async () => {
          const chunks: Buffer[] = [];
          for await (const chunk of req) {
            chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
          }
          const bodyBuf = Buffer.concat(chunks);
          const host = req.headers.host || 'localhost:5173';
          const rawProto = req.headers['x-forwarded-proto'];
          const proto =
            (Array.isArray(rawProto) ? rawProto[0] : rawProto)?.split(',')[0]?.trim() || 'http';
          const url = `${proto}://${host}${req.originalUrl || '/api/feedback'}`;
          const headers = new Headers();
          for (const [k, v] of Object.entries(req.headers)) {
            if (typeof v === 'string') headers.set(k, v);
            else if (Array.isArray(v)) headers.set(k, v.join(', '));
          }
          const method = req.method || 'GET';
          const webReq = new Request(url, {
            method,
            headers,
            ...(method !== 'GET' && method !== 'HEAD' ? { body: bodyBuf } : {}),
          });
          const webRes = await handleFeedbackRequest(webReq, {
            FEEDBACK_KV: devKv,
            FEEDBACK_ADMIN_TOKEN: process.env.FEEDBACK_ADMIN_TOKEN,
          });
          if (method === 'POST' && webRes.status === 201) {
            console.log(`[dev-feedback] Stored feedback (${devKv.entries.size} in dev memory KV)`);
          }
          res.statusCode = webRes.status;
          webRes.headers.forEach((val, key) => res.setHeader(key, val));
          res.end(Buffer.from(await webRes.arrayBuffer()));
        })().catch((err) => {
          res.statusCode = 500;
          res.setHeader('Content-Type', 'application/json; charset=utf-8');
          res.end(JSON.stringify({ ok: false, error: String(err) }));
        });
      });
    },
  };
}

/**
 * mpnn.worker.ts loads first-party same-origin ONNX Runtime Web WASM binaries from
 * `/vendor/ort/` via `wasmPaths` (synced from npm-locked `node_modules/onnxruntime-web`).
 * Stripping Vite's auto-emitted duplicate `ort-wasm-*.wasm` assets keeps every
 * output file under Cloudflare Pages' 25 MiB single-file asset limit.
 */
function stripUnusedOrtWasm(): Plugin {
  return {
    name: 'strip-unused-ort-wasm',
    generateBundle(_options, bundle) {
      for (const fileName of Object.keys(bundle)) {
        if (/ort-wasm.*\.wasm$/i.test(fileName)) {
          delete bundle[fileName];
        }
      }
    },
  };
}

/**
 * Serve `/llms.txt` dynamically in `vite dev` and emit `web/build/llms.txt`
 * during the client pass of `vite build` (copied into `web/build/` by adapter-static).
 */
function llmsTxtPlugin(): Plugin {
  let isBuild = false;
  let isSsrBuild = false;
  return {
    name: 'denovo-llms-txt',
    configResolved(config) {
      isBuild = config.command === 'build';
      isSsrBuild = Boolean(config.build?.ssr);
    },
    configureServer(server) {
      server.middlewares.use('/llms.txt', (req, res, next) => {
        if (req.method !== 'GET' && req.method !== 'HEAD') {
          next();
          return;
        }
        const reqPath = (req.url || '/').split('?')[0];
        if (reqPath !== '/' && reqPath !== '') {
          next();
          return;
        }
        try {
          const text = generateLlmsTxt();
          const buf = Buffer.from(text, 'utf8');
          res.statusCode = 200;
          res.setHeader('Content-Type', 'text/plain; charset=utf-8');
          res.setHeader('Cache-Control', 'no-cache');
          res.setHeader('Content-Length', String(buf.byteLength));
          res.end(req.method === 'HEAD' ? undefined : buf);
        } catch (err) {
          res.statusCode = 500;
          res.setHeader('Content-Type', 'text/plain; charset=utf-8');
          res.end(`Failed to generate /llms.txt: ${String(err)}`);
        }
      });
    },
    generateBundle() {
      if (!isBuild || isSsrBuild) return;
      this.emitFile({
        type: 'asset',
        fileName: 'llms.txt',
        source: generateLlmsTxt(),
      });
    },
  };
}

/**
 * Local `vite dev` middleware for `/api/sessions` backed by an in-memory R2 bucket
 * so Always-E2E-Encrypted Quick Cloud Links work end-to-end during local dev without wrangler.
 */
function devSessionApiPlugin(): Plugin {
  const devR2 = createMemoryR2Bucket();
  const devSecret = 'local-dev-session-hmac-secret-do-not-use-in-prod';
  return {
    name: 'dev-session-api',
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const origUrl = req.originalUrl || req.url || '';
        const pathname = origUrl.split('?')[0];
        if (
          pathname !== '/api/sessions' &&
          !pathname.startsWith('/api/sessions/') &&
          pathname !== '/api/campaigns' &&
          !pathname.startsWith('/api/campaigns/')
        ) {
          next();
          return;
        }
        void (async () => {
          const chunks: Buffer[] = [];
          for await (const chunk of req) {
            chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
          }
          const bodyBuf = Buffer.concat(chunks);
          const host = req.headers.host || 'localhost:5173';
          const rawProto = req.headers['x-forwarded-proto'];
          const proto =
            (Array.isArray(rawProto) ? rawProto[0] : rawProto)?.split(',')[0]?.trim() || 'http';
          const url = `${proto}://${host}${origUrl}`;
          const headers = new Headers();
          for (const [k, v] of Object.entries(req.headers)) {
            if (typeof v === 'string') headers.set(k, v);
            else if (Array.isArray(v)) headers.set(k, v.join(', '));
          }
          const method = req.method || 'GET';
          const webReq = new Request(url, {
            method,
            headers,
            ...(method !== 'GET' && method !== 'HEAD' ? { body: bodyBuf } : {}),
          });
          const webRes = await handleSessionApiRequest(webReq, {
            SESSIONS_R2: devR2,
            SESSIONS_ID_HMAC_SECRET: devSecret,
            SESSIONS_ADMIN_TOKEN: process.env.SESSIONS_ADMIN_TOKEN,
          });
          if (method === 'POST' && webRes.status === 201) {
            console.log(`[dev-sessions] Stored encrypted snapshot (${devR2.objects.size} in dev memory R2)`);
          }
          res.statusCode = webRes.status;
          webRes.headers.forEach((val, key) => res.setHeader(key, val));
          res.end(Buffer.from(await webRes.arrayBuffer()));
        })().catch((err) => {
          res.statusCode = 500;
          res.setHeader('Content-Type', 'application/json; charset=utf-8');
          res.end(JSON.stringify({ ok: false, error: String(err) }));
        });
      });
    },
  };
}

const explicitCloudSessionsFlag = process.env.VITE_PUBLIC_CLOUD_SESSIONS?.trim();
const isCfPagesProdBuild =
  process.env.CF_PAGES === '1' && process.env.CF_PAGES_BRANCH === 'main';

function resolveClientBuildSha(): string | null {
  const envSha = (process.env.CF_PAGES_COMMIT_SHA || process.env.GITHUB_SHA || '').trim();
  if (/^[0-9a-f]{7,40}$/i.test(envSha)) return envSha.toLowerCase();
  try {
    const out = execFileSync('git', ['rev-parse', 'HEAD'], {
      cwd: resolve(import.meta.dirname, '..'),
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
      timeout: 2000,
    }).trim();
    return /^[0-9a-f]{7,40}$/i.test(out) ? out.toLowerCase() : null;
  } catch {
    return null;
  }
}

const CLIENT_BUILD_SHA = resolveClientBuildSha();

export default defineConfig({
  define: {
    __DENOVO_BUILD_SHA__: JSON.stringify(CLIENT_BUILD_SHA),
    ...(explicitCloudSessionsFlag === '1' || explicitCloudSessionsFlag === '0'
      ? { 'import.meta.env.VITE_PUBLIC_CLOUD_SESSIONS': JSON.stringify(explicitCloudSessionsFlag) }
      : isCfPagesProdBuild
        ? { 'import.meta.env.VITE_PUBLIC_CLOUD_SESSIONS': JSON.stringify('1') }
        : {}),
  },
  plugins: [
    devFeedbackApiPlugin(),
    devSessionApiPlugin(),
    llmsTxtPlugin(),
    sveltekit({
      preprocess: vitePreprocess(),
      alias: {
        $lib: 'src/lib',
      },
      adapter: adapter({
        pages: 'build',
        assets: 'build',
        fallback: 'index.html',
        precompress: false,
        strict: true,
      }),
    }),
    stripUnusedOrtWasm(),
  ],
  resolve: {
    alias: [
      // proteinmpnn-web ships TS source in GitHub installs (prepack only runs on publish).
      // Alias straight to src/index.ts so Vite bundles it cleanly in workers & main thread.
      {
        find: /^proteinmpnn-web$/,
        replacement: resolve(import.meta.dirname, 'node_modules/proteinmpnn-web/src/index.ts'),
      },
      // In onnxruntime-web@1.31.1:
      // - `onnxruntime-web/webgpu` requires `ort-wasm-simd-threaded.asyncify.wasm` (27.42 MiB),
      //   and the default JSEP build `ort-wasm-simd-threaded.jsep.wasm` (28.15 MiB), both
      //   exceeding Cloudflare Pages' 25 MiB per-file asset limit.
      // - The JSEP build also omits `maxStorageBuffersPerShaderStage` in its WebGPU
      //   `requestDevice()` call, causing silent Concat pipeline validation errors.
      // Route WebGPU sessions to the modern C++ WebGPU EP via JSPI (`17.09 MiB < 25 MiB`),
      // and WASM sessions (Safari/Firefox/CPU fallback) to the lean WASM runtime (`14.16 MiB`).
      {
        find: /^onnxruntime-web\/webgpu$/,
        replacement: resolve(import.meta.dirname, 'node_modules/onnxruntime-web/dist/ort.jspi.bundle.min.mjs'),
      },
      {
        find: /^onnxruntime-web$/,
        replacement: resolve(import.meta.dirname, 'node_modules/onnxruntime-web/dist/ort.wasm.bundle.min.mjs'),
      },
    ],
  },
  // onnxruntime-web ships its own WASM artifacts and uses dynamic imports —
  // letting Vite optimize-deps it usually breaks the WASM resolution.
  optimizeDeps: {
    exclude: [
      'onnxruntime-web',
      'onnxruntime-web/webgpu',
      'onnxruntime-web/jspi',
      'onnxruntime-web/wasm',
      'quickjs-emscripten-core',
      '@jitl/quickjs-wasmfile-release-sync',
    ],
  },
  build: {
    rollupOptions: {
      output: {
        // Keep Svelte Flow in its own hashed immutable chunk while letting Vite naturally
        // code-split Mol*'s lazy dynamic imports.
        manualChunks(id) {
          if (!id.includes('node_modules')) return undefined;
          if (id.includes('/@xyflow/')) return 'vendor-xyflow';
          return undefined;
        },
      },
    },
  },
  worker: {
    format: 'es',
    plugins: () => [stripUnusedOrtWasm()],
  },
  // Keep Vite's strict filesystem boundary enabled; allow optional explicit preview hosts via VITE_ALLOWED_HOSTS.
  server: {
    fs: {
      strict: true,
      allow: [
        resolve(import.meta.dirname),
        resolve(import.meta.dirname, 'static'),
        resolve(import.meta.dirname, 'node_modules'),
      ],
    },
    allowedHosts: [
      'localhost',
      '127.0.0.1',
      ...(process.env.VITE_ALLOWED_HOSTS
        ? process.env.VITE_ALLOWED_HOSTS.split(',')
            .map((h) => h.trim())
            .filter(Boolean)
        : []),
    ],
  },
});
