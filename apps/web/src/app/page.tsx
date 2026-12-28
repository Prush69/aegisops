"use client";

import { useState } from "react";

const GATEWAY_URL = process.env.NEXT_PUBLIC_GATEWAY_URL ?? "http://localhost:8000";
const AGENT_URL = process.env.NEXT_PUBLIC_AGENT_URL ?? "http://localhost:8001";
const INGESTION_URL = process.env.NEXT_PUBLIC_INGESTION_URL ?? "http://localhost:8002";
const VOICE_WS_URL = process.env.NEXT_PUBLIC_VOICE_WS_URL ?? "ws://localhost:8003/ws/voice";

export default function AegisOpsConsole() {
  const [token, setToken] = useState("");
  const [tenantId, setTenantId] = useState("acme");
  const [email, setEmail] = useState("ops@acme.io");
  const [password, setPassword] = useState("StrongPass123!");
  const [authStatus, setAuthStatus] = useState("Not signed in");

  const [agentQuery, setAgentQuery] = useState("What is the enterprise refund policy?");
  const [agentResult, setAgentResult] = useState<string>("");

  const [sqlInput, setSqlInput] = useState("SELECT id, amount, status FROM invoices LIMIT 25");
  const [sqlOutput, setSqlOutput] = useState<string>("");

  const [hitlItems, setHitlItems] = useState<string>("");
  const [voiceTranscript, setVoiceTranscript] = useState("Check my enterprise invoice status");
  const [voiceResult, setVoiceResult] = useState<string>("");

  async function handleLogin(mode: "login" | "register") {
    try {
      const endpoint = mode === "login" ? "/v1/auth/login" : "/v1/auth/register";
      const body =
        mode === "login"
          ? { email, password }
          : { email, password, tenant_id: tenantId, role: "operator" };
      const res = await fetch(`${GATEWAY_URL}${endpoint}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!res.ok) {
        setAuthStatus(`Error (${res.status}): ${JSON.stringify(data)}`);
        return;
      }
      setToken(data.access_token ?? "");
      setAuthStatus(`Authenticated as ${email} (tenant=${data.tenant_id ?? tenantId})`);
    } catch (err) {
      setAuthStatus(`Network error: ${String(err)}`);
    }
  }

  async function runAgent() {
    const res = await fetch(`${AGENT_URL}/v1/agent/run`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
      body: JSON.stringify({ query: agentQuery, tenant_id: tenantId, entity_id: "default" }),
    });
    setAgentResult(JSON.stringify(await res.json(), null, 2));
  }

  async function runSql() {
    const res = await fetch(`${INGESTION_URL}/v1/sql/compile-execute`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
      body: JSON.stringify({ sql: sqlInput, execute: true }),
    });
    setSqlOutput(JSON.stringify(await res.json(), null, 2));
  }

  async function fetchHitl() {
    const res = await fetch(`${INGESTION_URL}/v1/hitl/queue`, {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
    });
    setHitlItems(JSON.stringify(await res.json(), null, 2));
  }

  function testVoiceWs() {
    const ws = new WebSocket(VOICE_WS_URL);
    ws.onopen = () => {
      ws.send(JSON.stringify({ type: "init", tenant_id: tenantId }));
      ws.send(JSON.stringify({ type: "utterance", transcript: voiceTranscript }));
    };
    ws.onmessage = (evt) => {
      setVoiceResult((prev) => `${prev}\n${evt.data}`.trim());
    };
    ws.onerror = () => {
      setVoiceResult("WebSocket connection failed (ensure services/voice is running on :8003)");
    };
  }

  return (
    <main className="container">
      <header style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 20 }}>
        <div>
          <h1 style={{ margin: 0 }}>AegisOps Control Plane</h1>
          <p style={{ margin: "4px 0 0", color: "var(--muted)" }}>
            LLMOps Gateway · LangGraph Multi-Agent &amp; 11-Layer RAG · sqlglot RLS · Voice AI
          </p>
        </div>
        <div style={{ display: "flex", gap: 8 }}>
          <a href="http://localhost:3001" target="_blank" rel="noreferrer">
            <button className="secondary">Grafana</button>
          </a>
          <a href="http://localhost:9090" target="_blank" rel="noreferrer">
            <button className="secondary">Prometheus</button>
          </a>
        </div>
      </header>

      <section className="card" style={{ marginBottom: 16 }}>
        <h2 style={{ marginTop: 0 }}>Tenant JWT Authentication</h2>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginBottom: 8 }}>
          <input value={tenantId} onChange={(e) => setTenantId(e.target.value)} placeholder="Tenant ID" />
          <input value={email} onChange={(e) => setEmail(e.target.value)} placeholder="Email" />
          <input type="password" value={password} onChange={(e) => setPassword(e.target.value)} placeholder="Password" />
          <button onClick={() => handleLogin("login")}>Sign In</button>
          <button className="secondary" onClick={() => handleLogin("register")}>Register</button>
        </div>
        <small style={{ color: "var(--muted)" }}>{authStatus}</small>
      </section>

      <div className="grid">
        <section className="card">
          <h3 style={{ marginTop: 0 }}>Agent &amp; 11-Layer RAG Runner</h3>
          <textarea rows={3} style={{ width: "100%", marginBottom: 8 }} value={agentQuery} onChange={(e) => setAgentQuery(e.target.value)} />
          <button onClick={runAgent}>Run Multi-Agent Graph</button>
          <pre>{agentResult || "// Agent trajectory, RAG citations & HITL state will appear here"}</pre>
        </section>

        <section className="card">
          <h3 style={{ marginTop: 0 }}>AST-Safe SQL Workbench (sqlglot RLS)</h3>
          <textarea rows={3} style={{ width: "100%", marginBottom: 8 }} value={sqlInput} onChange={(e) => setSqlInput(e.target.value)} />
          <button onClick={runSql}>Compile &amp; Execute</button>
          <pre>{sqlOutput || "// Compiled RLS SQL and tenant-isolated rows will appear here"}</pre>
        </section>

        <section className="card">
          <h3 style={{ marginTop: 0 }}>HITL Escalation Queue</h3>
          <button onClick={fetchHitl}>Refresh Pending Reviews</button>
          <pre>{hitlItems || "// Low-confidence OCR & high-stakes agent approvals"}</pre>
        </section>

        <section className="card">
          <h3 style={{ marginTop: 0 }}>Real-Time Voice WS Tester</h3>
          <input style={{ width: "100%", marginBottom: 8 }} value={voiceTranscript} onChange={(e) => setVoiceTranscript(e.target.value)} />
          <button onClick={testVoiceWs}>Send Voice Turn</button>
          <pre>{voiceResult || "// Silero VAD + Turn Detector + Gemini STT/TTS events"}</pre>
        </section>
      </div>
    </main>
  );
}
