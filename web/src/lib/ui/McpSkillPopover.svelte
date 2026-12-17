<script lang="ts">
  interface Props {
    liveStatus: 'off' | 'connecting' | 'connected' | 'disconnected';
    onClose: () => void;
  }

  let { liveStatus, onClose }: Props = $props();

  type ClientTab = 'claude' | 'antigravity' | 'cursor' | 'codex';
  let activeTab = $state<ClientTab>('claude');
  let copiedKey = $state<string | null>(null);
  let copyTimer: ReturnType<typeof setTimeout> | null = null;

  const SKILL_URL = 'https://denovo.run/skill.md';
  const AGENT_PROMPT =
    'Read https://denovo.run/skill.md and connect denovo-mcp so we can build and run workflows live in my browser.';
  const DOWNLOAD_CMD = 'curl -qfsS -o denovo-mcp.mjs https://denovo.run/denovo-mcp.mjs';

  const CLIENT_CONFIGS: Record<ClientTab, { label: string; hint: string; code: string }> = {
    claude: {
      label: 'Claude Code',
      hint: 'CLI (run once after downloading denovo-mcp.mjs):',
      code: 'claude mcp add denovo -- node /absolute/path/to/denovo-mcp.mjs',
    },
    antigravity: {
      label: 'Antigravity',
      hint: '~/.gemini/antigravity/mcp_config.json:',
      code: `{\n  "mcpServers": {\n    "denovo": {\n      "command": "node",\n      "args": ["/absolute/path/to/denovo-mcp.mjs"]\n    }\n  }\n}`,
    },
    cursor: {
      label: 'Cursor',
      hint: '.cursor/mcp.json:',
      code: `{\n  "mcpServers": {\n    "denovo": {\n      "command": "node",\n      "args": ["/absolute/path/to/denovo-mcp.mjs"]\n    }\n  }\n}`,
    },
    codex: {
      label: 'Codex',
      hint: '~/.codex/config.toml:',
      code: `[mcp_servers.denovo]\ncommand = "node"\nargs = ["/absolute/path/to/denovo-mcp.mjs"]`,
    },
  };

  async function copyText(key: string, text: string) {
    try {
      await navigator.clipboard.writeText(text);
      copiedKey = key;
      if (copyTimer) clearTimeout(copyTimer);
      copyTimer = setTimeout(() => {
        copiedKey = null;
      }, 1800);
    } catch {
      /* ignore clipboard refusal */
    }
  }
</script>

<div class="mcp-pop" role="dialog" aria-label="Connect coding agents via MCP and skill.md">
  <div class="mcp-head">
    <div class="mcp-head-title">
      <span class="mcp-title">Agent &amp; MCP Skill</span>
      {#if liveStatus === 'connected'}
        <span class="mcp-badge mcp-badge-live">Live</span>
      {:else if liveStatus === 'connecting'}
        <span class="mcp-badge mcp-badge-warn">Pairing…</span>
      {:else}
        <span class="mcp-badge">Beta</span>
      {/if}
    </div>
    <button type="button" class="mcp-close" aria-label="Close" onclick={onClose}>×</button>
  </div>

  <p class="mcp-lead">
    Let Claude Code, Antigravity, Cursor, or Codex build and run workflows on your local GPU while you watch in 3D.
  </p>

  <div class="mcp-section">
    <div class="mcp-row-head">
      <span class="mcp-label">1. Give your agent the skill</span>
      <button type="button" class="mcp-copy" onclick={() => copyText('prompt', AGENT_PROMPT)}>
        {copiedKey === 'prompt' ? 'Copied ✓' : 'Copy prompt'}
      </button>
    </div>
    <pre class="mcp-code mcp-code-wrap">{AGENT_PROMPT}</pre>
  </div>

  <div class="mcp-section">
    <div class="mcp-row-head">
      <span class="mcp-label">2. Single-file MCP server (Node 20+, zero deps)</span>
      <button type="button" class="mcp-copy" onclick={() => copyText('dl', DOWNLOAD_CMD)}>
        {copiedKey === 'dl' ? 'Copied ✓' : 'Copy'}
      </button>
    </div>
    <pre class="mcp-code mcp-code-wrap">{DOWNLOAD_CMD}</pre>
  </div>

  <div class="mcp-section">
    <div class="mcp-tabs" role="tablist" aria-label="MCP client config">
      {#each Object.entries(CLIENT_CONFIGS) as [id, cfg] (id)}
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === id}
          class="mcp-tab"
          class:active={activeTab === id}
          onclick={() => (activeTab = id as ClientTab)}
        >
          {cfg.label}
        </button>
      {/each}
    </div>
    <div class="mcp-row-head mcp-hint-row">
      <span class="mcp-hint">{CLIENT_CONFIGS[activeTab].hint}</span>
      <button
        type="button"
        class="mcp-copy"
        onclick={() => copyText(`cfg-${activeTab}`, CLIENT_CONFIGS[activeTab].code)}
      >
        {copiedKey === `cfg-${activeTab}` ? 'Copied ✓' : 'Copy'}
      </button>
    </div>
    <pre class="mcp-code" class:mcp-code-wrap={activeTab === 'claude'}>{CLIENT_CONFIGS[activeTab].code}</pre>
  </div>

  <div class="mcp-links">
    <a href="/skill.md" target="_blank" rel="noopener noreferrer">skill.md ↗</a>
    <a href="/llms.txt" target="_blank" rel="noopener noreferrer">llms.txt ↗</a>
    <a href="/denovo-mcp.mjs" download="denovo-mcp.mjs">denovo-mcp.mjs ↓</a>
    <button type="button" class="mcp-link-btn" onclick={() => copyText('url', SKILL_URL)}>
      {copiedKey === 'url' ? 'URL Copied ✓' : 'Copy skill URL'}
    </button>
  </div>

  <div class="mcp-foot">
    100% local <code>127.0.0.1</code> bridge · Chrome/Edge desktop · explicit human click gates for scripts, MSA &amp; downloads.
  </div>
</div>

<style>
  .mcp-pop {
    position: absolute;
    top: calc(100% + 6px);
    right: 0;
    width: min(440px, calc(100vw - 24px));
    background: var(--bg-surface);
    border: 1px solid var(--border-strong);
    border-radius: 10px;
    box-shadow: 0 14px 36px rgba(0, 0, 0, 0.45), var(--node-shadow);
    padding: 13px 15px;
    z-index: 60;
    color: var(--text-primary);
    display: flex;
    flex-direction: column;
    gap: 10px;
  }

  .mcp-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }

  .mcp-head-title {
    display: flex;
    align-items: center;
    gap: 7px;
  }

  .mcp-title {
    font-size: 13px;
    font-weight: 700;
    letter-spacing: -0.01em;
  }

  .mcp-badge {
    font-size: 10px;
    font-weight: 600;
    padding: 1px 6px;
    border-radius: 999px;
    background: var(--bg-surface-2);
    color: var(--text-secondary);
    border: 1px solid var(--border-strong);
  }

  .mcp-badge-live {
    background: rgba(16, 185, 129, 0.16);
    color: #10b981;
    border-color: rgba(16, 185, 129, 0.4);
  }

  .mcp-badge-warn {
    background: rgba(245, 158, 11, 0.16);
    color: #f59e0b;
    border-color: rgba(245, 158, 11, 0.4);
  }

  .mcp-close {
    background: transparent;
    border: none;
    color: var(--text-muted);
    font-size: 18px;
    line-height: 1;
    cursor: pointer;
    padding: 0 4px;
  }
  .mcp-close:hover {
    color: var(--text-primary);
  }

  .mcp-lead {
    margin: 0;
    font-size: 11.5px;
    line-height: 1.45;
    color: var(--text-secondary);
  }

  .mcp-section {
    display: flex;
    flex-direction: column;
    gap: 5px;
  }

  .mcp-row-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }

  .mcp-label {
    font-size: 11px;
    font-weight: 600;
    color: var(--text-primary);
  }

  .mcp-hint-row {
    margin-top: 2px;
  }

  .mcp-hint {
    font-size: 10.5px;
    color: var(--text-muted);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }

  .mcp-copy {
    background: var(--bg-surface-2);
    color: var(--text-secondary);
    border: 1px solid var(--border-strong);
    border-radius: 5px;
    padding: 2px 7px;
    font-size: 10.5px;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
  }
  .mcp-copy:hover {
    background: var(--bg-surface-hover);
    color: var(--text-primary);
    border-color: var(--accent);
  }

  .mcp-code {
    margin: 0;
    padding: 7px 9px;
    border-radius: 6px;
    background: var(--bg-canvas);
    border: 1px solid var(--border-subtle);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 10.5px;
    line-height: 1.45;
    color: var(--text-primary);
    overflow-x: auto;
    user-select: all;
  }

  .mcp-code-wrap {
    white-space: pre-wrap;
    word-break: break-word;
  }

  .mcp-tabs {
    display: flex;
    gap: 4px;
    flex-wrap: wrap;
  }

  .mcp-tab {
    background: var(--bg-surface-2);
    color: var(--text-secondary);
    border: 1px solid var(--border-subtle);
    border-radius: 5px;
    padding: 3px 8px;
    font-size: 11px;
    font-weight: 600;
    cursor: pointer;
  }
  .mcp-tab:hover {
    background: var(--bg-surface-hover);
    color: var(--text-primary);
  }
  .mcp-tab.active {
    background: var(--accent);
    color: #fff;
    border-color: var(--accent);
  }

  .mcp-links {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    padding-top: 4px;
    border-top: 1px solid var(--border-subtle);
    font-size: 11px;
    font-weight: 600;
  }

  .mcp-links a,
  .mcp-link-btn {
    color: var(--accent);
    text-decoration: none;
    background: transparent;
    border: none;
    padding: 0;
    font: inherit;
    cursor: pointer;
  }
  .mcp-links a:hover,
  .mcp-link-btn:hover {
    text-decoration: underline;
  }

  .mcp-foot {
    font-size: 10.5px;
    line-height: 1.4;
    color: var(--text-muted);
  }
  .mcp-foot code {
    font-size: 10px;
  }
</style>
