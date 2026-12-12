import { useCallback, useEffect, useRef, useState } from "react";
import Markdown from "./Markdown";
import {
  fetchStats,
  initialEndpoint,
  normalize,
  saveEndpoint,
  streamChat,
  type Message,
  type Stats,
  type StreamResult,
} from "../lib/api";
import { device, fmt } from "../lib/data";
import { gsap, useGSAP } from "../lib/motion";

type Turn = Message & { meta?: StreamResult; error?: string };
type Status = "checking" | "online" | "offline";

const SUGGESTIONS = [
  "In three sentences, how does a transformer’s KV cache speed up text generation?",
  "Write a Python function that merges two sorted lists.",
  "Give me three tips for writing a clear commit message.",
];

const METER_CELLS = 64;

function useStats(endpoint: string, fast: boolean) {
  const [stats, setStats] = useState<Stats | null>(null);
  const [status, setStatus] = useState<Status>("checking");

  useEffect(() => {
    let alive = true;
    let timer: number | undefined;
    const controller = new AbortController();
    const poll = async () => {
      try {
        const next = await fetchStats(endpoint, controller.signal);
        if (!alive) return;
        setStats(next);
        setStatus("online");
      } catch {
        if (!alive) return;
        setStatus("offline");
      }
      if (alive) timer = window.setTimeout(poll, document.hidden ? 5000 : fast ? 300 : 1500);
    };
    setStatus("checking");
    poll();
    return () => {
      alive = false;
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [endpoint, fast]);

  return { stats, status };
}

function Metric({ value, unit, label }: { value: string; unit?: string; label: string }) {
  return (
    <div className="metric">
      <div className="value">{value}{unit && <small>{unit}</small>}</div>
      <div className="label">{label}</div>
    </div>
  );
}

export default function Console() {
  const root = useRef<HTMLElement>(null);
  const transcript = useRef<HTMLDivElement>(null);
  const abort = useRef<AbortController | null>(null);
  const [endpoint, setEndpoint] = useState(initialEndpoint);
  const [draftEndpoint, setDraftEndpoint] = useState(endpoint);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [maxTokens, setMaxTokens] = useState(256);
  const [temperature, setTemperature] = useState(0.7);
  const { stats, status } = useStats(endpoint, busy);
  const onCpu = status === "online" && stats?.device === "cpu";
  const sizedForCpu = useRef(false);

  useEffect(() => {
    if (onCpu && !sizedForCpu.current) {
      sizedForCpu.current = true;
      setMaxTokens((n) => Math.min(n, 128));
    }
  }, [onCpu]);
  const last = [...turns].reverse().find((t) => t.meta)?.meta;

  useGSAP(
    () => {
      const mm = gsap.matchMedia();
      mm.add("(prefers-reduced-motion: no-preference)", () => {
        gsap.from(".console", { y: 32, opacity: 0, duration: 0.9, ease: "expo.out", scrollTrigger: { trigger: ".console", start: "top 85%" } });
      });
      return () => mm.revert();
    },
    { scope: root },
  );

  useEffect(() => {
    const el = transcript.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [turns]);

  useEffect(() => () => abort.current?.abort(), []);

  const applyEndpoint = () => {
    const next = normalize(draftEndpoint);
    if (!next || next === endpoint) return;
    saveEndpoint(next);
    setEndpoint(next);
  };

  const send = useCallback(
    async (text: string) => {
      const prompt = text.trim();
      if (!prompt || busy) return;
      const history: Message[] = [...turns.filter((t) => !t.error).map(({ role, content }) => ({ role, content })), { role: "user", content: prompt }];
      setTurns((t) => [...t, { role: "user", content: prompt }, { role: "assistant", content: "" }]);
      setInput("");
      setBusy(true);
      const controller = new AbortController();
      abort.current = controller;
      const patch = (fn: (t: Turn) => Turn) => setTurns((all) => [...all.slice(0, -1), fn(all[all.length - 1])]);
      try {
        const meta = await streamChat(endpoint, history, { maxTokens, temperature }, (delta) => patch((t) => ({ ...t, content: t.content + delta })), controller.signal);
        patch((t) => ({ ...t, meta }));
      } catch (err) {
        if (controller.signal.aborted) patch((t) => ({ ...t, error: t.content ? undefined : "stopped" }));
        else patch((t) => ({ ...t, error: err instanceof Error ? err.message : String(err) }));
      } finally {
        abort.current = null;
        setBusy(false);
      }
    },
    [busy, endpoint, maxTokens, temperature, turns],
  );

  const tokS = last && last.ttftMs !== null && last.completionTokens > 1
    ? (last.completionTokens - 1) / ((last.elapsedMs - last.ttftMs) / 1000)
    : null;
  const used = stats ? stats.kv_blocks_used / Math.max(1, stats.kv_blocks) : 0;
  const lit = Math.round(used * METER_CELLS);
  const origin = window.location.origin;

  return (
    <section className="section" id="console" ref={root}>
      <div className="page">
        <div className="section-head">
          <h2>Talk to the engine directly.</h2>
          <p>
            This console streams from the engine’s OpenAI-compatible API and reads its live state: time to first
            token, decode speed, KV blocks in use and prefix-cache hits, straight from the scheduler.
          </p>
        </div>

        <div className="console">
          <div className="console-main">
            <div className="console-bar">
              <span className={`status-dot ${status}`} aria-hidden="true" />
              <span>
                {status === "online" && stats
                  ? `${stats.model} · ${stats.hardware ?? stats.device ?? "unknown device"} · ${stats.weights ?? ""}`
                  : status === "checking" ? "connecting…" : "engine offline"}
              </span>
              <form className="endpoint" onSubmit={(e) => { e.preventDefault(); applyEndpoint(); }}>
                <span>endpoint</span>
                <input
                  aria-label="Engine endpoint"
                  value={draftEndpoint}
                  onChange={(e) => setDraftEndpoint(e.target.value)}
                  onBlur={applyEndpoint}
                  spellCheck={false}
                />
              </form>
            </div>

            {status === "offline" && (
              <div className="offline" role="status">
                <strong>The engine isn’t reachable at {endpoint}.</strong>
                <p>
                  The hosted engine sleeps when idle and takes a minute or two to wake. To use your own, start it with{" "}
                  <code>python -m minillm.server.app --cors-origins {origin}</code> and point the endpoint above at it.
                </p>
              </div>
            )}

            {onCpu && (
              <div className="host-note" role="note">
                Connected to a free 2-vCPU host: fp32 weights, no CUDA graphs or Triton kernels, so expect a few
                tokens per second. The benchmarks above were measured on an {device.gpu}.
              </div>
            )}

            <div className="transcript" ref={transcript} data-lenis-prevent aria-live="polite">
              {turns.length === 0 ? (
                <div className="empty">
                  <h3>Ready when you are.</h3>
                  <p>Pick a prompt below or write your own. Responses stream token by token as the engine produces them.</p>
                </div>
              ) : (
                turns.map((t, i) => (
                  <div className={`msg ${t.role}`} key={i}>
                    <div className="msg-role">{t.role === "user" ? "You" : "minillm"}</div>
                    <div className="msg-body">
                      {t.role === "assistant" ? <Markdown text={t.content} /> : t.content}
                      {busy && i === turns.length - 1 && !t.content && <span className="caret" aria-hidden="true" />}
                    </div>
                    {t.meta && (
                      <div className="msg-meta">
                        <span>{t.meta.completionTokens} tokens</span>
                        <span>first token {fmt(t.meta.ttftMs ?? 0)} ms</span>
                        <span>{(t.meta.elapsedMs / 1000).toFixed(2)} s total</span>
                        {t.meta.finishReason === "length" && <span>stopped at max tokens</span>}
                      </div>
                    )}
                    {t.error && <div className="msg-meta" style={{ color: "var(--warn)" }}>{t.error}</div>}
                  </div>
                ))
              )}
            </div>

            {turns.length === 0 && (
              <div className="suggestions">
                {SUGGESTIONS.map((s) => (
                  <button key={s} type="button" onClick={() => send(s)} disabled={busy || status !== "online"}>{s}</button>
                ))}
              </div>
            )}

            <form className="composer" onSubmit={(e) => { e.preventDefault(); send(input); }}>
              <textarea
                rows={1}
                value={input}
                placeholder={status === "online" ? "Message minillm…" : "Connect an engine to start"}
                aria-label="Message"
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    send(input);
                  }
                }}
              />
              {busy ? (
                <button type="button" className="stop" onClick={() => abort.current?.abort()}>Stop</button>
              ) : (
                <button type="submit" disabled={!input.trim() || status !== "online"}>Send</button>
              )}
            </form>
          </div>

          <aside className="console-side" aria-label="Engine telemetry">
            <div className="side-section">
              <div className="side-title">Last response</div>
              <div className="metric-grid">
                <Metric value={last?.ttftMs != null ? fmt(last.ttftMs) : "–"} unit="ms" label="time to first token" />
                <Metric value={tokS ? fmt(tokS, 1) : "–"} unit="tok/s" label="decode speed" />
                <Metric value={last ? String(last.promptTokens) : "–"} label="prompt tokens" />
                <Metric value={last ? String(last.completionTokens) : "–"} label="output tokens" />
              </div>
            </div>
            <div className="side-section">
              <div className="side-title">KV cache</div>
              <div className="kv-meter" aria-hidden="true">
                {Array.from({ length: METER_CELLS }, (_, i) => <span key={i} className={i < lit ? "on" : ""} />)}
              </div>
              <div className="kv-caption">
                <span>{stats ? `${fmt(stats.kv_blocks_used)} / ${fmt(stats.kv_blocks)} blocks` : "–"}</span>
                <span>{stats ? `${(used * 100).toFixed(1)}%` : ""}</span>
              </div>
            </div>
            <div className="side-section">
              <div className="side-title">Engine</div>
              <div className="metric-grid">
                <Metric value={stats ? String(stats.running) : "–"} label="running" />
                <Metric value={stats ? String(stats.waiting) : "–"} label="waiting" />
                <Metric value={stats ? `${Math.round(stats.prefix_hit_rate * 100)}` : "–"} unit="%" label="prefix cache hits" />
                <Metric value={stats ? fmt(stats.requests_finished) : "–"} label="requests served" />
              </div>
            </div>
            <div className="side-section">
              <div className="side-title">Sampling</div>
              <div className="controls">
                <div className="control">
                  <label htmlFor="max-tokens"><span>max tokens</span><span>{maxTokens}</span></label>
                  <input id="max-tokens" type="range" min={16} max={1024} step={16} value={maxTokens} onChange={(e) => setMaxTokens(Number(e.target.value))} />
                </div>
                <div className="control">
                  <label htmlFor="temperature"><span>temperature</span><span>{temperature.toFixed(2)}</span></label>
                  <input id="temperature" type="range" min={0} max={1.5} step={0.05} value={temperature} onChange={(e) => setTemperature(Number(e.target.value))} />
                </div>
              </div>
            </div>
          </aside>
        </div>
      </div>
    </section>
  );
}
