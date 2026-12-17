// Shared real-GPU headless Chromium harness for the parity suite.
//
// Zero dependencies: a node:http static server on 127.0.0.1:<ephemeral> plus the Chrome DevTools
// Protocol over --remote-debugging-pipe. The flag set is the one verified against the NVIDIA Vulkan
// ICD on the GB10 box (see artios-webgpu/test/backbone-gpu.test.mjs); the hard guardrail below
// refuses to run on a software (SwiftShader / lavapipe) adapter unless --allow-software is passed,
// because a SwiftShader PASS says nothing about the WGSL the user's GPU will execute.
import { spawn } from 'node:child_process';
import { createReadStream, existsSync, readdirSync, statSync } from 'node:fs';
import { createServer } from 'node:http';
import { homedir } from 'node:os';
import { extname, join, normalize, sep } from 'node:path';

export const CHROME_FLAGS = [
  '--no-sandbox',
  '--disable-gpu-sandbox',
  '--enable-unsafe-webgpu',
  '--enable-webgpu-developer-features',
  '--ignore-gpu-blocklist',
  '--enable-features=Vulkan',
  '--use-angle=vulkan',
  '--use-vulkan=native',
  '--disable-vulkan-surface',
  '--enable-dawn-features=vulkan_enable_f16_on_nvidia',
  // No --user-data-dir, and --password-store=basic: an on-disk profile makes the network service
  // block on a D-Bus keyring call, stalling navigation.
  '--password-store=basic',
  '--disable-background-timer-throttling',
  '--disable-renderer-backgrounding',
  '--remote-debugging-pipe',
];

/** Forces the software adapter; only used with --allow-software on machines without a usable GPU. */
export const SOFTWARE_FLAGS = ['--use-webgpu-adapter=swiftshader', '--enable-unsafe-swiftshader'];

const NVIDIA_ICD = '/usr/share/vulkan/icd.d/nvidia_icd.json';

const MIME = {
  '.js': 'text/javascript',
  '.mjs': 'text/javascript',
  '.html': 'text/html',
  '.json': 'application/json',
  '.wasm': 'application/wasm',
  '.wgsl': 'text/plain',
  '.txt': 'text/plain',
  '.pdb': 'text/plain',
  '.cif': 'text/plain',
  '.sdf': 'text/plain',
  '.yaml': 'text/plain',
  '.bin': 'application/octet-stream',
  '.safetensors': 'application/octet-stream',
};

/**
 * Chromium binary: $PARITY_CHROME, else the newest Playwright chrome-headless-shell, else the newest
 * Playwright chromium (run with --headless=new).
 */
export function findChrome(explicit = process.env.PARITY_CHROME) {
  if (explicit) return existsSync(explicit) ? { path: explicit, headlessFlag: /headless-shell/.test(explicit) ? null : '--headless=new' } : null;
  const cache = process.env.PLAYWRIGHT_BROWSERS_PATH || join(homedir(), '.cache/ms-playwright');
  if (!existsSync(cache)) return null;
  const builds = (prefix) =>
    readdirSync(cache)
      .filter((d) => d.startsWith(prefix))
      .sort((a, b) => Number(b.slice(prefix.length)) - Number(a.slice(prefix.length)));
  for (const dir of builds('chromium_headless_shell-')) {
    for (const sub of readdirSync(join(cache, dir))) {
      const p = join(cache, dir, sub, 'chrome-headless-shell');
      if (existsSync(p)) return { path: p, headlessFlag: null };
    }
  }
  for (const dir of builds('chromium-')) {
    for (const sub of readdirSync(join(cache, dir))) {
      const p = join(cache, dir, sub, 'chrome');
      if (existsSync(p)) return { path: p, headlessFlag: '--headless=new' };
    }
  }
  return null;
}

/**
 * Static server. `mounts` maps URL prefixes ("/vendor/") to absolute directories; the longest
 * matching prefix wins. Symlinked weight directories are followed, `..` escapes are not.
 * COOP/COEP/CORP are always sent so pages are cross-origin isolated (SharedArrayBuffer, wasm threads).
 */
export function startServer(mounts) {
  const table = Object.entries(mounts)
    .map(([prefix, dir]) => [prefix.endsWith('/') ? prefix : `${prefix}/`, dir.endsWith(sep) ? dir : dir + sep])
    .sort((a, b) => b[0].length - a[0].length);
  const baseHeaders = {
    'cache-control': 'no-store',
    'cross-origin-opener-policy': 'same-origin',
    'cross-origin-embedder-policy': 'require-corp',
    'cross-origin-resource-policy': 'same-origin',
  };
  const server = createServer((req, res) => {
    let pathname;
    try {
      pathname = decodeURIComponent(new URL(req.url, 'http://localhost').pathname);
    } catch {
      res.writeHead(400, baseHeaders).end('bad request');
      return;
    }
    if (pathname === '/') {
      res.writeHead(200, { ...baseHeaders, 'content-type': 'text/html' });
      res.end('<!doctype html><meta charset="utf-8"><title>parity</title>');
      return;
    }
    if (pathname === '/favicon.ico') {
      res.writeHead(204, baseHeaders).end();
      return;
    }
    for (const [prefix, dir] of table) {
      if (!pathname.startsWith(prefix)) continue;
      const file = normalize(join(dir, pathname.slice(prefix.length)));
      if (!file.startsWith(dir)) break;
      let st;
      try {
        st = statSync(file);
      } catch {
        break;
      }
      if (!st.isFile()) break;
      res.writeHead(200, { ...baseHeaders, 'content-type': MIME[extname(file)] ?? 'application/octet-stream', 'content-length': st.size });
      if (req.method === 'HEAD') res.end();
      else createReadStream(file).on('error', () => res.destroy()).pipe(res);
      return;
    }
    res.writeHead(404, baseHeaders).end('not found');
  });
  return new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => resolve(server));
  });
}

/** Minimal CDP client over Chrome's fd 3 (in) / fd 4 (out) pipe. */
function cdpClient(proc) {
  const pending = new Map();
  const listeners = [];
  let buf = '';
  let id = 0;
  let closed = null;
  proc.stdio[4].on('data', (chunk) => {
    buf += chunk.toString('utf8');
    let i;
    while ((i = buf.indexOf('\0')) >= 0) {
      const msg = JSON.parse(buf.slice(0, i));
      buf = buf.slice(i + 1);
      if (msg.id && pending.has(msg.id)) {
        const { resolve, reject } = pending.get(msg.id);
        pending.delete(msg.id);
        if (msg.error) reject(new Error(`${msg.error.message} ${msg.error.data ?? ''}`));
        else resolve(msg.result);
      } else if (msg.method) {
        for (const l of listeners) l(msg);
      }
    }
  });
  const fail = (err) => {
    closed = err;
    for (const { reject } of pending.values()) reject(err);
    pending.clear();
  };
  proc.on('exit', (code, signal) => fail(new Error(`browser exited (code ${code}, signal ${signal})`)));
  return {
    send(method, params = {}, sessionId) {
      if (closed) return Promise.reject(closed);
      return new Promise((resolve, reject) => {
        const msgId = ++id;
        pending.set(msgId, { resolve, reject });
        proc.stdio[3].write(JSON.stringify({ id: msgId, method, params, sessionId }) + '\0');
      });
    },
    on(fn) {
      listeners.push(fn);
    },
    fail,
  };
}

// Injected into the page and every worker before any script runs: every GPUDevice reports
// uncapturederror / unexpected device loss through console.error, which is a test failure.
const REALM_HOOK = `(() => {
  const g = globalThis;
  if (g.__parityHooked) return;
  g.__parityHooked = true;
  if (typeof GPUAdapter !== 'undefined') {
    const orig = GPUAdapter.prototype.requestDevice;
    GPUAdapter.prototype.requestDevice = async function (...args) {
      const device = await orig.apply(this, args);
      device.addEventListener('uncapturederror', (e) => console.error('[parity:uncapturederror] ' + (e.error?.message ?? String(e.error))));
      device.lost.then((info) => { if (info.reason !== 'destroyed') console.error('[parity:devicelost] ' + info.reason + ': ' + info.message); });
      return device;
    };
  }
  g.addEventListener?.('unhandledrejection', (e) => console.error('[parity:unhandledrejection] ' + (e.reason?.stack ?? String(e.reason))));
})()`;

const PROBE = `(async () => {
  if (!navigator.gpu) return { error: 'navigator.gpu is undefined (WebGPU disabled in this Chromium)' };
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return { error: 'navigator.gpu.requestAdapter() returned null' };
  const info = adapter.info ?? {};
  return {
    vendor: info.vendor ?? '',
    architecture: info.architecture ?? '',
    device: info.device ?? '',
    description: info.description ?? '',
    isFallbackAdapter: Boolean(info.isFallbackAdapter ?? adapter.isFallbackAdapter ?? false),
    features: [...adapter.features].sort(),
    shaderF16: adapter.features.has('shader-f16'),
    subgroups: adapter.features.has('subgroups'),
    maxBufferSize: adapter.limits.maxBufferSize,
    maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    crossOriginIsolated: globalThis.crossOriginIsolated === true,
    userAgent: navigator.userAgent,
  };
})()`;

const SOFTWARE_RE = /swiftshader|llvmpipe|lavapipe|softpipe|software|microsoft basic render/i;

/**
 * The hard guardrail. Returns { ok, software, reason }.
 * A fallback adapter (or anything that names a software rasteriser) is rejected unless allowSoftware.
 */
export function validateAdapterInfo(info, { allowSoftware = false } = {}) {
  if (!info || info.error) return { ok: false, software: false, reason: info?.error ?? 'no adapter info' };
  const software = info.isFallbackAdapter === true || SOFTWARE_RE.test(`${info.vendor} ${info.architecture} ${info.device} ${info.description}`);
  if (software && !allowSoftware) {
    return {
      ok: false,
      software,
      reason:
        `WebGPU adapter is a SOFTWARE fallback (vendor="${info.vendor}" architecture="${info.architecture}" description="${info.description}" isFallbackAdapter=${info.isFallbackAdapter}). ` +
        'Parity on SwiftShader does not validate the real GPU path. Fix the Vulkan ICD / Chromium flags, or pass --allow-software to run anyway.',
    };
  }
  return { ok: true, software, reason: software ? 'software adapter explicitly allowed (--allow-software)' : 'hardware adapter' };
}

export function formatAdapterInfo(info) {
  if (!info || info.error) return `adapter: ${info?.error ?? 'unavailable'}`;
  return [
    `vendor=${info.vendor || '?'}`,
    `architecture=${info.architecture || '?'}`,
    `device=${info.device || '?'}`,
    `description="${info.description || ''}"`,
    `isFallbackAdapter=${info.isFallbackAdapter}`,
    `shader-f16=${info.shaderF16}`,
    `subgroups=${info.subgroups}`,
    `maxBufferSize=${info.maxBufferSize}`,
  ].join(' ');
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function remoteText(arg) {
  if ('value' in arg) return typeof arg.value === 'string' ? arg.value : JSON.stringify(arg.value);
  return arg.description ?? arg.unserializableValue ?? '';
}

/**
 * Launch Chromium, serve `mounts`, validate the adapter and return a session:
 *   { url, adapterInfo, errors, evaluate(expression, { timeoutMs }), close() }
 * `errors` accumulates console.error output, page exceptions and uncaptured WebGPU errors from the
 * page and all of its workers; the runner turns any entry into a FAIL.
 */
export async function launchBrowser({ mounts, allowSoftware = false, chromePath, onConsole = () => {}, ignoreConsoleErrors = [] } = {}) {
  const chrome = findChrome(chromePath ?? process.env.PARITY_CHROME);
  if (!chrome) throw new Error('No Chromium found. Run `npx playwright install chromium` in web/ or set PARITY_CHROME=/path/to/chrome-headless-shell.');
  const server = await startServer(mounts);
  const url = `http://127.0.0.1:${server.address().port}/`;
  const env = { ...process.env };
  if (existsSync(NVIDIA_ICD) && !env.VK_ICD_FILENAMES && !allowSoftware) env.VK_ICD_FILENAMES = NVIDIA_ICD;
  delete env.DISPLAY;
  delete env.WAYLAND_DISPLAY;
  const flags = [...CHROME_FLAGS, ...(chrome.headlessFlag ? [chrome.headlessFlag] : []), ...(allowSoftware && process.env.PARITY_FORCE_SWIFTSHADER === '1' ? SOFTWARE_FLAGS : [])];
  const proc = spawn(chrome.path, [...flags, 'about:blank'], { env, stdio: ['ignore', 'ignore', 'pipe', 'pipe', 'pipe'] });
  let stderr = '';
  proc.stderr.on('data', (d) => {
    stderr = (stderr + d).slice(-20000);
  });
  const errors = [];
  const ignore = ignoreConsoleErrors.map((s) => new RegExp(s));
  const pushError = (kind, text) => {
    if (ignore.some((re) => re.test(text))) return;
    errors.push({ kind, text });
  };
  let closed = false;
  const close = async () => {
    if (closed) return;
    closed = true;
    proc.kill('SIGKILL');
    await new Promise((r) => server.close(r));
  };

  try {
    const cdp = cdpClient(proc);
    let page = null;
    for (let i = 0; i < 150 && !page; i++) {
      const { targetInfos } = await cdp.send('Target.getTargets');
      page = targetInfos.find((t) => t.type === 'page');
      if (!page) await sleep(100);
    }
    if (!page) throw new Error('page target never appeared');
    const { sessionId } = await cdp.send('Target.attachToTarget', { targetId: page.targetId, flatten: true });
    const realms = new Map([[sessionId, 'page']]);

    cdp.on((msg) => {
      const realm = realms.get(msg.sessionId);
      if (msg.method === 'Target.attachedToTarget') {
        // Dedicated/shared workers: install the hook before the worker script runs.
        const sid = msg.params.sessionId;
        realms.set(sid, msg.params.targetInfo.type);
        (async () => {
          try {
            await cdp.send('Runtime.enable', {}, sid);
            await cdp.send('Runtime.evaluate', { expression: REALM_HOOK }, sid);
            await cdp.send('Target.setAutoAttach', { autoAttach: true, waitForDebuggerOnStart: true, flatten: true }, sid).catch(() => {});
          } finally {
            await cdp.send('Runtime.runIfWaitingForDebugger', {}, sid).catch(() => {});
          }
        })().catch(() => {});
        return;
      }
      if (!realm) return;
      if (msg.method === 'Runtime.consoleAPICalled') {
        const text = msg.params.args.map(remoteText).join(' ');
        const level = msg.params.type;
        if (level === 'error' || level === 'assert') pushError(`console.error (${realm})`, text);
        onConsole({ level, text, realm });
      } else if (msg.method === 'Runtime.exceptionThrown') {
        const d = msg.params.exceptionDetails;
        pushError(`pageerror (${realm})`, d?.exception?.description ?? d?.text ?? 'unknown exception');
      } else if (msg.method === 'Log.entryAdded') {
        const e = msg.params.entry;
        // console-api / javascript / worker entries already arrive through the Runtime domain.
        if (e.level === 'error' && ['network', 'security', 'rendering', 'other'].includes(e.source)) pushError(`log (${e.source})`, `${e.text}${e.url ? ` — ${e.url}` : ''}`);
      } else if (msg.method === 'Inspector.targetCrashed') {
        pushError('crash', `${realm} target crashed`);
        if (realm === 'page') cdp.fail(new Error('page crashed (renderer or GPU process died)'));
      }
    });

    await cdp.send('Runtime.enable', {}, sessionId);
    await cdp.send('Log.enable', {}, sessionId);
    await cdp.send('Page.enable', {}, sessionId);
    await cdp.send('Inspector.enable', {}, sessionId).catch(() => {});
    await cdp.send('Page.addScriptToEvaluateOnNewDocument', { source: REALM_HOOK }, sessionId);
    await cdp.send('Target.setAutoAttach', { autoAttach: true, waitForDebuggerOnStart: true, flatten: true }, sessionId);
    await cdp.send('Page.navigate', { url }, sessionId);
    for (let i = 0; i < 150; i++) {
      const r = await cdp.send('Runtime.evaluate', { expression: 'location.href + "|" + document.readyState', returnByValue: true }, sessionId);
      if (r.result.value === `${url}|complete`) break;
      if (i === 149) throw new Error(`navigation to ${url} never completed (${r.result.value})`);
      await sleep(100);
    }

    const evaluate = async (expression, { timeoutMs = 30 * 60 * 1000 } = {}) => {
      let timer;
      const timeout = new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error(`timed out after ${Math.round(timeoutMs / 1000)}s`)), timeoutMs);
      });
      try {
        const res = await Promise.race([cdp.send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true }, sessionId), timeout]);
        if (res.exceptionDetails) throw new Error(res.exceptionDetails.exception?.description ?? res.exceptionDetails.text);
        return res.result.value;
      } finally {
        clearTimeout(timer);
      }
    };

    const callFunction = async (functionDeclaration, args = [], { timeoutMs = 30 * 60 * 1000 } = {}) => {
      let timer;
      const timeout = new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error(`timed out after ${Math.round(timeoutMs / 1000)}s`)), timeoutMs);
      });
      try {
        const exec = async () => {
          const ctx = await cdp.send('Runtime.evaluate', { expression: 'globalThis', returnByValue: false }, sessionId);
          if (ctx.exceptionDetails || !ctx.result?.objectId) {
            throw new Error(ctx.exceptionDetails?.exception?.description ?? 'Failed to acquire globalThis handle');
          }
          try {
            const res = await cdp.send('Runtime.callFunctionOn', {
              objectId: ctx.result.objectId,
              functionDeclaration,
              arguments: args.map((value) => ({ value })),
              awaitPromise: true,
              returnByValue: true,
            }, sessionId);
            if (res.exceptionDetails) throw new Error(res.exceptionDetails.exception?.description ?? res.exceptionDetails.text);
            return res.result.value;
          } finally {
            await cdp.send('Runtime.releaseObject', { objectId: ctx.result.objectId }, sessionId).catch(() => {});
          }
        };
        return await Promise.race([exec(), timeout]);
      } finally {
        clearTimeout(timer);
      }
    };

    const adapterInfo = await evaluate(PROBE, { timeoutMs: 60000 });
    const verdict = validateAdapterInfo(adapterInfo, { allowSoftware });
    if (!verdict.ok) {
      const err = new Error(verdict.reason);
      err.code = 'PARITY_ADAPTER_REJECTED';
      err.adapterInfo = adapterInfo;
      throw err;
    }
    return { url, adapterInfo, software: verdict.software, errors, evaluate, callFunction, close, stderrTail: () => stderr.split('\n').slice(-30).join('\n') };
  } catch (e) {
    await close();
    if (e.code !== 'PARITY_ADAPTER_REJECTED') e.message += `\n--- browser stderr (tail) ---\n${stderr.split('\n').slice(-20).join('\n')}`;
    throw e;
  }
}
