#!/usr/bin/env node
// @ts-nocheck
/**
 * Minimal zero-dependency stdio MCP server for denovo.run (`server/denovo-mcp.mjs`).
 *
 * Lets Antigravity, Claude Code, Codex, or OpenHands:
 *   1. Inspect available denovo.run blocks & Flow DSL (`denovo_list_blocks`)
 *   2. Validate & build canonical workflow links (`denovo_validate_workflow`)
 *   3. Populate your live open denovo.run browser canvas (`denovo_set_workflow`)
 *   4. Run workflows live while you watch WebGPU / colabfold-cuda + 3D Mol* (`denovo_run_workflow`)
 *   5. Retrieve compact structured results — pLDDT, pTM, ipTM, ipSAE, scRMSD, sequences (`denovo_get_workflow`)
 *   6. Cancel an active run (`denovo_cancel_run`) or get the live pairing URL (`denovo_get_live_url`)
 *
 * Security invariants:
 * - Binds strictly to `127.0.0.1` loopback.
 * - CORS + Chrome Private Network Access locked strictly to `https://denovo.run`,
 *   `https://proteindesign.space`, and loopback dev origins (`http://localhost:*`, `http://127.0.0.1:*`).
 * - Requires a random per-boot 24-byte Bearer/SSE pairing token (`#tok=...`).
 * - Logs ONLY to stderr so stdout remains clean JSON-RPC 2.0 MCP framing.
 */

import http from 'node:http';
import crypto from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import readline from 'node:readline';

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(__dirname, '..');
const BUILT_WORKER_PATH = resolve(REPO_ROOT, 'web/build/_worker.js');
const BUILT_LLMS_PATH = resolve(REPO_ROOT, 'web/build/llms.txt');

const SERVER_INFO = {
  name: 'denovo-run-mcp',
  version: '0.1.0',
};

const SUPPORTED_PROTOCOL_VERSION = '2024-11-05';

function parseCliArgs(argv) {
  let port = Number(process.env.DENOVO_MCP_PORT || 8795);
  let token = (process.env.DENOVO_MCP_TOKEN || '').trim();
  let appUrl = (process.env.DENOVO_APP_URL || 'https://denovo.run').trim().replace(/\/+$/, '');
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--port' && argv[i + 1]) {
      port = Number(argv[++i]);
    } else if (arg === '--token' && argv[i + 1]) {
      token = String(argv[++i]).trim();
    } else if (arg === '--app-url' && argv[i + 1]) {
      appUrl = String(argv[++i]).trim().replace(/\/+$/, '');
    }
  }
  if (!Number.isInteger(port) || port < 0 || port > 65535) port = 8795;
  if (!token) {
    token = crypto.randomBytes(24).toString('base64url');
  }
  return { port, token, appUrl };
}

function isAllowedOrigin(origin) {
  if (!origin || typeof origin !== 'string') return false;
  let parsed;
  try {
    parsed = new URL(origin);
  } catch {
    return false;
  }
  if (parsed.origin === 'https://denovo.run' || parsed.origin === 'https://proteindesign.space') {
    return true;
  }
  if (
    parsed.protocol === 'http:' &&
    (parsed.hostname === 'localhost' || parsed.hostname === '127.0.0.1' || parsed.hostname === '[::1]')
  ) {
    return true;
  }
  return false;
}

function constantTimeEquals(a, b) {
  if (typeof a !== 'string' || typeof b !== 'string' || !a || !b) return false;
  const ba = Buffer.from(a, 'utf8');
  const bb = Buffer.from(b, 'utf8');
  if (ba.length !== bb.length) return false;
  return crypto.timingSafeEqual(ba, bb);
}

let cachedWorkerModule = null;

async function validateWorkflowLocallyOrRemote(flowInput, appUrl) {
  // Prefer local compiled `_worker.js` for 0-latency offline exact parity with denovo.run/api/link
  if (existsSync(BUILT_WORKER_PATH)) {
    try {
      if (!cachedWorkerModule) {
        cachedWorkerModule = await import(pathToFileURL(BUILT_WORKER_PATH).href);
      }
      if (typeof cachedWorkerModule?.default?.fetch === 'function') {
        const req = new Request(`${appUrl}/api/link`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(
            typeof flowInput === 'string' ? { flow: flowInput } : { graph: flowInput },
          ),
        });
        const res = await cachedWorkerModule.default.fetch(req, {
          ASSETS: { fetch: async () => new Response('Not found', { status: 404 }) },
        });
        return await res.json();
      }
    } catch {
      /* fall through to remote /api/link */
    }
  }

  const res = await fetch(`${appUrl}/api/link`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(
      typeof flowInput === 'string' ? { flow: flowInput } : { graph: flowInput },
    ),
  });
  return await res.json();
}

async function loadBlocksCatalogText(appUrl) {
  if (existsSync(BUILT_LLMS_PATH)) {
    try {
      return readFileSync(BUILT_LLMS_PATH, 'utf8');
    } catch {
      /* fall through */
    }
  }
  try {
    const res = await fetch(`${appUrl}/llms.txt`);
    if (res.ok) return await res.text();
  } catch {
    /* fall through */
  }
  return 'Could not load llms.txt locally or remotely. Run `npm --prefix web run build` or check network access to https://denovo.run/llms.txt.';
}

/**
 * Create the local loopback HTTP+SSE Live Bridge + MCP tool dispatcher (testable in Vitest).
 */
export function createDenovoMcpBridge(options = {}) {
  const requestedPort = options.port ?? 8795;
  const token = options.token || crypto.randomBytes(24).toString('base64url');
  const appUrl = (options.appUrl || 'https://denovo.run').replace(/\/+$/, '');
  const validateFlowImpl =
    options.validateFlow || ((flowInput) => validateWorkflowLocallyOrRemote(flowInput, appUrl));
  const loadCatalogImpl = options.loadCatalog || (() => loadBlocksCatalogText(appUrl));

  /** @type {Set<http.ServerResponse>} */
  const sseClients = new Set();
  /** @type {Map<string, { resolve: (v: any) => void; reject: (e: Error) => void; timer: ReturnType<typeof setTimeout> }>} */
  const pendingCommands = new Map();
  /** @type {Record<string, unknown> | null} */
  let latestTabState = null;
  /** @type {{ flow: string; name?: string } | null} */
  let pendingInitialWorkflow = null;
  let boundPort = requestedPort;

  function setCorsHeaders(req, res) {
    const origin = req.headers.origin;
    if (origin && isAllowedOrigin(origin)) {
      res.setHeader('Access-Control-Allow-Origin', origin);
      res.setHeader('Vary', 'Origin');
      res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
      res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Authorization');
      res.setHeader('Access-Control-Allow-Private-Network', 'true');
    }
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Cache-Control', 'no-store');
  }

  function sendJson(req, res, status, payload) {
    setCorsHeaders(req, res);
    res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8' });
    res.end(JSON.stringify(payload));
  }

  function checkBearerAuth(req) {
    const auth = req.headers.authorization || '';
    const m = /^Bearer\s+(.+)$/i.exec(auth.trim());
    return Boolean(m && constantTimeEquals(m[1].trim(), token));
  }

  function broadcastSse(payload) {
    const frame = `data: ${JSON.stringify(payload)}\n\n`;
    for (const client of sseClients) {
      try {
        client.write(frame);
      } catch {
        sseClients.delete(client);
      }
    }
  }

  function sendTabCommand(cmd, timeoutMs = 15000) {
    if (sseClients.size === 0) {
      return Promise.reject(
        new Error(
          `No denovo.run browser tab is connected yet. Open ${getLiveUrls().production} in Chrome to connect your live canvas.`,
        ),
      );
    }
    const cmdId = crypto.randomBytes(12).toString('base64url');
    return new Promise((resolveCmd, rejectCmd) => {
      const timer = setTimeout(() => {
        pendingCommands.delete(cmdId);
        rejectCmd(new Error(`Timed out after ${Math.round(timeoutMs / 1000)}s waiting for browser tab reply.`));
      }, timeoutMs);
      pendingCommands.set(cmdId, { resolve: resolveCmd, reject: rejectCmd, timer });
      broadcastSse({ ...cmd, cmdId });
    });
  }

  function getLiveUrls() {
    const bridge = `http://127.0.0.1:${boundPort}`;
    const suffix = `/?live=${encodeURIComponent(bridge)}#tok=${token}`;
    return {
      production: `${appUrl}${suffix}`,
      viteDev: `http://localhost:5173${suffix}`,
      selfhost: `http://127.0.0.1:8790${suffix}`,
      bridgeOrigin: bridge,
      token,
    };
  }

  const httpServer = http.createServer((req, res) => {
    const url = new URL(req.url || '/', `http://127.0.0.1:${boundPort}`);

    if (req.method === 'OPTIONS') {
      setCorsHeaders(req, res);
      res.writeHead(204);
      res.end();
      return;
    }

    if (req.method === 'GET' && url.pathname === '/mcp-bridge/health') {
      sendJson(req, res, 200, {
        ok: true,
        connectedTabs: sseClients.size,
      });
      return;
    }

    if (req.method === 'GET' && url.pathname === '/mcp-bridge/events') {
      const providedTok = (url.searchParams.get('tok') || '').trim();
      if (!constantTimeEquals(providedTok, token)) {
        sendJson(req, res, 401, { ok: false, error: 'Unauthorized bridge token.' });
        return;
      }
      setCorsHeaders(req, res);
      res.writeHead(200, {
        'Content-Type': 'text/event-stream; charset=utf-8',
        'Cache-Control': 'no-cache, no-transform',
        Connection: 'keep-alive',
      });
      res.write(': connected\n\n');
      sseClients.add(res);

      // If Antigravity queued a workflow before the user opened the tab, push it right away!
      if (pendingInitialWorkflow) {
        const queued = pendingInitialWorkflow;
        pendingInitialWorkflow = null;
        const cmdId = `init-${crypto.randomBytes(6).toString('base64url')}`;
        res.write(`data: ${JSON.stringify({ type: 'set_workflow', cmdId, ...queued })}\n\n`);
      }

      const heartbeat = setInterval(() => {
        try {
          res.write(': ping\n\n');
        } catch {
          clearInterval(heartbeat);
          sseClients.delete(res);
        }
      }, 20000);

      req.on('close', () => {
        clearInterval(heartbeat);
        sseClients.delete(res);
      });
      return;
    }

    if (req.method === 'POST' && (url.pathname === '/mcp-bridge/reply' || url.pathname === '/mcp-bridge/state')) {
      if (!checkBearerAuth(req)) {
        sendJson(req, res, 401, { ok: false, error: 'Unauthorized bridge token.' });
        return;
      }
      const chunks = [];
      let total = 0;
      const MAX_BODY = 2 * 1024 * 1024;
      req.on('data', (chunk) => {
        total += chunk.length;
        if (total > MAX_BODY) {
          req.destroy();
          return;
        }
        chunks.push(chunk);
      });
      req.on('end', () => {
        let parsed;
        try {
          parsed = JSON.parse(Buffer.concat(chunks).toString('utf8'));
        } catch {
          sendJson(req, res, 400, { ok: false, error: 'Invalid JSON body.' });
          return;
        }

        if (url.pathname === '/mcp-bridge/state') {
          latestTabState = parsed;
          sendJson(req, res, 200, { ok: true });
          return;
        }

        const cmdId = typeof parsed?.cmdId === 'string' ? parsed.cmdId : '';
        const pending = pendingCommands.get(cmdId);
        if (pending) {
          clearTimeout(pending.timer);
          pendingCommands.delete(cmdId);
          if (parsed.ok) {
            pending.resolve(parsed.result ?? { ok: true });
          } else {
            pending.reject(new Error(typeof parsed.error === 'string' ? parsed.error : 'Tab command failed.'));
          }
        }
        sendJson(req, res, 200, { ok: true });
      });
      return;
    }

    sendJson(req, res, 404, { ok: false, error: 'Not found.' });
  });

  const TOOLS = [
    {
      name: 'denovo_get_live_url',
      description:
        'Get the local live-bridge URL to open in Chrome so Antigravity can populate and run workflows on denovo.run while the user watches in real time.',
      inputSchema: {
        type: 'object',
        properties: {},
      },
    },
    {
      name: 'denovo_list_blocks',
      description:
        'Return the denovo.run Flow DSL specification, available protein design/folding/scoring blocks, short codes, ports, and parameters (from llms.txt).',
      inputSchema: {
        type: 'object',
        properties: {
          filter: {
            type: 'string',
            description: 'Optional case-insensitive keyword filter (e.g., "af2", "mpnn", "rfd4", "ct").',
          },
        },
      },
    },
    {
      name: 'denovo_validate_workflow',
      description:
        'Validate a denovo.run Flow DSL string (e.g., "pdb(id=1ubq) -> mpnn(n=4) -> af2()") and return parsed nodes, edges, validation errors, and shareable URLs.',
      inputSchema: {
        type: 'object',
        properties: {
          flow: {
            type: 'string',
            description: 'Flow DSL string (e.g. "pdb(id=6mrr) -> mpnn(n=4) -> af2() -> score()").',
          },
        },
        required: ['flow'],
      },
    },
    {
      name: 'denovo_set_workflow',
      description:
        'Validate a Flow DSL workflow and populate it immediately on the user\'s live connected denovo.run browser canvas.',
      inputSchema: {
        type: 'object',
        properties: {
          flow: {
            type: 'string',
            description: 'Flow DSL string to load onto the live canvas.',
          },
          name: {
            type: 'string',
            description: 'Optional display title for the workflow.',
          },
        },
        required: ['flow'],
      },
    },
    {
      name: 'denovo_get_workflow',
      description:
        'Read the current live canvas workflow, running status, and compact computed results (pLDDT, pTM, ipTM, ipSAE, scRMSD, sequences — never raw PDB blobs) from the connected denovo.run browser tab.',
      inputSchema: {
        type: 'object',
        properties: {},
      },
    },
    {
      name: 'denovo_run_workflow',
      description:
        'Execute the workflow live on the user\'s connected denovo.run browser tab (WebGPU or self-hosted colabfold-cuda) while the user watches, then return compact structured metrics and top sequences. Optionally pass `flow` to populate and run in one call.',
      inputSchema: {
        type: 'object',
        properties: {
          flow: {
            type: 'string',
            description: 'Optional Flow DSL string to populate on the canvas before running.',
          },
          bypassCache: {
            type: 'boolean',
            description: 'Set true to force recomputation instead of reusing memoized node outputs.',
          },
          upToNodeId: {
            type: 'string',
            description: 'Optional node ID to run only the upstream subgraph up to that node.',
          },
          timeoutSeconds: {
            type: 'number',
            description: 'Maximum seconds to wait for execution to finish (default 300, max 1800).',
          },
        },
      },
    },
    {
      name: 'denovo_cancel_run',
      description: 'Cancel the currently executing workflow run on the connected denovo.run browser tab.',
      inputSchema: {
        type: 'object',
        properties: {},
      },
    },
  ];

  async function callTool(name, args = {}) {
    if (name === 'denovo_get_live_url') {
      const urls = getLiveUrls();
      return {
        ok: true,
        connectedTabs: sseClients.size,
        liveUrl: urls.production,
        devLiveUrl: urls.viteDev,
        selfhostLiveUrl: urls.selfhost,
        latestState: latestTabState,
      };
    }

    if (name === 'denovo_list_blocks') {
      const fullText = await loadCatalogImpl();
      const filter = typeof args.filter === 'string' ? args.filter.trim().toLowerCase() : '';
      if (!filter) {
        return { ok: true, chars: fullText.length, llmsTxt: fullText };
      }
      const matchingLines = fullText
        .split('\n')
        .filter((line) => line.toLowerCase().includes(filter));
      return {
        ok: true,
        filter,
        matchingLineCount: matchingLines.length,
        excerpt: matchingLines.slice(0, 120).join('\n'),
      };
    }

    if (name === 'denovo_validate_workflow') {
      const flow = typeof args.flow === 'string' ? args.flow.trim() : '';
      if (!flow) {
        return { ok: false, error: 'Missing required "flow" string.' };
      }
      return await validateFlowImpl(flow);
    }

    if (name === 'denovo_set_workflow') {
      const flow = typeof args.flow === 'string' ? args.flow.trim() : '';
      if (!flow) {
        return { ok: false, error: 'Missing required "flow" string.' };
      }
      const validated = await validateFlowImpl(flow);
      if (!validated?.ok) {
        return {
          ok: false,
          error: 'Workflow validation failed.',
          errors: validated?.errors ?? [],
        };
      }
      const urls = getLiveUrls();
      if (sseClients.size === 0) {
        pendingInitialWorkflow = {
          flow,
          ...(typeof args.name === 'string' && args.name.trim() ? { name: args.name.trim() } : {}),
        };
        return {
          ok: true,
          appliedToTab: false,
          queuedForNextTab: true,
          message:
            'No live browser tab connected yet — workflow is validated and queued. Open liveUrl in Chrome and it will auto-populate immediately.',
          liveUrl: urls.production,
          devLiveUrl: urls.viteDev,
          shareUrl: validated.url,
          shortUrl: validated.shortUrl,
          nodes: validated.nodes,
          edges: validated.edges,
        };
      }

      const tabReply = await sendTabCommand(
        {
          type: 'set_workflow',
          flow,
          ...(typeof args.name === 'string' && args.name.trim() ? { name: args.name.trim() } : {}),
        },
        15000,
      );
      return {
        ok: true,
        appliedToTab: true,
        liveUrl: urls.production,
        shareUrl: validated.url,
        shortUrl: validated.shortUrl,
        tabReply,
      };
    }

    if (name === 'denovo_get_workflow') {
      if (sseClients.size === 0) {
        return {
          ok: false,
          connectedTabs: 0,
          liveUrl: getLiveUrls().production,
          error: 'No denovo.run browser tab is currently connected. Open liveUrl first.',
        };
      }
      const state = await sendTabCommand({ type: 'get_workflow' }, 15000);
      return { ok: true, connectedTabs: sseClients.size, state };
    }

    if (name === 'denovo_run_workflow') {
      const flow = typeof args.flow === 'string' && args.flow.trim() ? args.flow.trim() : undefined;
      if (flow) {
        const validated = await validateFlowImpl(flow);
        if (!validated?.ok) {
          return {
            ok: false,
            error: 'Workflow validation failed before run.',
            errors: validated?.errors ?? [],
          };
        }
      }
      if (sseClients.size === 0) {
        if (flow) {
          pendingInitialWorkflow = { flow };
        }
        return {
          ok: false,
          connectedTabs: 0,
          liveUrl: getLiveUrls().production,
          devLiveUrl: getLiveUrls().viteDev,
          error:
            'No live denovo.run browser tab is connected yet. Open liveUrl in Chrome so the workflow can run live on your GPU while you watch.',
        };
      }
      const rawTimeout = Number(args.timeoutSeconds ?? 300);
      const timeoutMs =
        Math.max(10, Math.min(1800, Number.isFinite(rawTimeout) ? rawTimeout : 300)) * 1000;
      const runResult = await sendTabCommand(
        {
          type: 'run_workflow',
          ...(flow ? { flow } : {}),
          bypassCache: Boolean(args.bypassCache),
          ...(typeof args.upToNodeId === 'string' && args.upToNodeId.trim()
            ? { upToNodeId: args.upToNodeId.trim() }
            : {}),
        },
        timeoutMs,
      );
      return {
        ok: true,
        ...runResult,
      };
    }

    if (name === 'denovo_cancel_run') {
      if (sseClients.size === 0) {
        return { ok: false, error: 'No connected browser tab.' };
      }
      const reply = await sendTabCommand({ type: 'cancel_run' }, 10000);
      return { ok: true, ...reply };
    }

    throw new Error(`Unknown MCP tool "${name}".`);
  }

  async function handleJsonRpcMessage(msg) {
    if (!msg || typeof msg !== 'object') return null;
    const { id, method, params } = msg;

    // Notifications have no id and expect no response
    if (id === undefined || id === null) {
      return null;
    }

    try {
      if (method === 'initialize') {
        const clientProto =
          typeof params?.protocolVersion === 'string' && params.protocolVersion
            ? params.protocolVersion
            : SUPPORTED_PROTOCOL_VERSION;
        return {
          jsonrpc: '2.0',
          id,
          result: {
            protocolVersion: clientProto,
            capabilities: {
              tools: {},
            },
            serverInfo: SERVER_INFO,
          },
        };
      }

      if (method === 'ping') {
        return { jsonrpc: '2.0', id, result: {} };
      }

      if (method === 'tools/list') {
        return {
          jsonrpc: '2.0',
          id,
          result: { tools: TOOLS },
        };
      }

      if (method === 'tools/call') {
        const toolName = typeof params?.name === 'string' ? params.name : '';
        const toolArgs =
          params?.arguments && typeof params.arguments === 'object' ? params.arguments : {};
        try {
          const data = await callTool(toolName, toolArgs);
          return {
            jsonrpc: '2.0',
            id,
            result: {
              content: [{ type: 'text', text: JSON.stringify(data, null, 2) }],
              isError: data?.ok === false,
            },
          };
        } catch (err) {
          return {
            jsonrpc: '2.0',
            id,
            result: {
              content: [
                {
                  type: 'text',
                  text: JSON.stringify(
                    { ok: false, error: err instanceof Error ? err.message : String(err) },
                    null,
                    2,
                  ),
                },
              ],
              isError: true,
            },
          };
        }
      }

      return {
        jsonrpc: '2.0',
        id,
        error: { code: -32601, message: `Method not found: ${String(method)}` },
      };
    } catch (err) {
      return {
        jsonrpc: '2.0',
        id,
        error: {
          code: -32603,
          message: err instanceof Error ? err.message : String(err),
        },
      };
    }
  }

  async function listen() {
    await new Promise((resolveListen, rejectListen) => {
      const onError = (err) => {
        if (err?.code === 'EADDRINUSE' && requestedPort !== 0) {
          httpServer.removeListener('error', onError);
          httpServer.listen(0, '127.0.0.1', () => {
            const addr = httpServer.address();
            boundPort = typeof addr === 'object' && addr ? addr.port : 0;
            resolveListen();
          });
          return;
        }
        rejectListen(err);
      };
      httpServer.once('error', onError);
      httpServer.listen(requestedPort, '127.0.0.1', () => {
        httpServer.removeListener('error', onError);
        const addr = httpServer.address();
        boundPort = typeof addr === 'object' && addr ? addr.port : requestedPort;
        resolveListen();
      });
    });
    return getLiveUrls();
  }

  async function close() {
    for (const [, p] of pendingCommands) {
      clearTimeout(p.timer);
      p.reject(new Error('MCP bridge shutting down.'));
    }
    pendingCommands.clear();
    for (const client of sseClients) {
      try {
        client.end();
      } catch {
        /* ignore */
      }
    }
    sseClients.clear();
    await new Promise((resolveClose) => httpServer.close(() => resolveClose()));
  }

  return {
    httpServer,
    listen,
    close,
    getLiveUrls,
    callTool,
    handleJsonRpcMessage,
    getConnectedTabCount: () => sseClients.size,
  };
}

async function runCli() {
  const cli = parseCliArgs(process.argv.slice(2));
  const bridge = createDenovoMcpBridge(cli);
  const urls = await bridge.listen();

  process.stderr.write(
    `[denovo-mcp] Live canvas bridge listening on ${urls.bridgeOrigin}\n` +
      `[denovo-mcp] Open in browser (production): ${urls.production}\n` +
      `[denovo-mcp] Open in browser (local dev):  ${urls.viteDev}\n`,
  );

  const rl = readline.createInterface({
    input: process.stdin,
    crlfDelay: Infinity,
  });

  rl.on('line', (line) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    let parsed;
    try {
      parsed = JSON.parse(trimmed);
    } catch {
      process.stdout.write(
        JSON.stringify({
          jsonrpc: '2.0',
          id: null,
          error: { code: -32700, message: 'Parse error' },
        }) + '\n',
      );
      return;
    }
    void bridge.handleJsonRpcMessage(parsed).then((resp) => {
      if (resp !== null) {
        process.stdout.write(JSON.stringify(resp) + '\n');
      }
    });
  });

  const shutdown = () => {
    void bridge.close().finally(() => process.exit(0));
  };
  process.on('SIGINT', shutdown);
  process.on('SIGTERM', shutdown);
  rl.on('close', shutdown);
}

const isDirectRun =
  process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isDirectRun) {
  runCli().catch((err) => {
    process.stderr.write(`[denovo-mcp] Fatal: ${err instanceof Error ? err.stack : String(err)}\n`);
    process.exit(1);
  });
}
