export type Stats = {
  model: string;
  max_len: number;
  device?: string;
  hardware?: string;
  weights?: string;
  uptime_s: number;
  requests_finished: number;
  requests_rejected: number;
  prompt_tokens: number;
  generation_tokens: number;
  ttft_ms_mean: number | null;
  running: number;
  waiting: number;
  kv_blocks: number;
  kv_blocks_used: number;
  kv_block_size: number;
  prefix_hit_rate: number;
  preemptions: number;
  engine_steps: number;
};

export type Message = { role: "user" | "assistant"; content: string };

export type StreamResult = {
  ttftMs: number | null;
  elapsedMs: number;
  completionTokens: number;
  promptTokens: number;
  finishReason: string | null;
};

const STORAGE_KEY = "minillm.endpoint";
const DEFAULT_ENDPOINT = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

export function initialEndpoint() {
  const fromQuery = new URLSearchParams(window.location.search).get("api");
  if (fromQuery) return normalize(fromQuery);
  return normalize(window.localStorage.getItem(STORAGE_KEY) ?? DEFAULT_ENDPOINT);
}

export function saveEndpoint(url: string) {
  window.localStorage.setItem(STORAGE_KEY, normalize(url));
}

export function normalize(url: string) {
  return url.trim().replace(/\/+$/, "");
}

export async function fetchStats(endpoint: string, signal?: AbortSignal): Promise<Stats> {
  const res = await fetch(`${endpoint}/v1/stats`, { signal, cache: "no-store" });
  if (!res.ok) throw new Error(`stats returned ${res.status}`);
  return res.json();
}

export async function streamChat(
  endpoint: string,
  messages: Message[],
  options: { maxTokens: number; temperature: number },
  onDelta: (text: string) => void,
  signal: AbortSignal,
): Promise<StreamResult> {
  const started = performance.now();
  const res = await fetch(`${endpoint}/v1/chat/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: "minillm",
      messages,
      stream: true,
      stream_options: { include_usage: true },
      max_tokens: options.maxTokens,
      temperature: options.temperature,
    }),
    signal,
  });
  if (!res.ok || !res.body) {
    const body = await res.json().catch(() => null);
    throw new Error(body?.error?.message ?? `request failed with ${res.status}`);
  }

  const result: StreamResult = { ttftMs: null, elapsedMs: 0, completionTokens: 0, promptTokens: 0, finishReason: null };
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let boundary;
    while ((boundary = buffer.indexOf("\n\n")) >= 0) {
      const event = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      for (const line of event.split("\n")) {
        if (!line.startsWith("data: ")) continue;
        const data = line.slice(6);
        if (data === "[DONE]") continue;
        const chunk = JSON.parse(data);
        if (chunk.error) throw new Error(chunk.error.message);
        if (chunk.usage) {
          result.completionTokens = chunk.usage.completion_tokens;
          result.promptTokens = chunk.usage.prompt_tokens;
        }
        const choice = chunk.choices?.[0];
        if (choice?.finish_reason) result.finishReason = choice.finish_reason;
        const text = choice?.delta?.content;
        if (text) {
          if (result.ttftMs === null) result.ttftMs = performance.now() - started;
          onDelta(text);
        }
      }
    }
  }
  result.elapsedMs = performance.now() - started;
  return result;
}
