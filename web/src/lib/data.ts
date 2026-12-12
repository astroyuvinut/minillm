import decode from "@results/decode.json";
import batching from "@results/batching.json";
import memory from "@results/memory.json";
import prefix from "@results/prefix.json";
import quant from "@results/quant.json";
import hf from "@results/hf_comparison.json";
import bandwidth from "@results/bandwidth.json";
import server from "@results/server_int8.json";

export const REPO_URL = "https://github.com/astroyuvinut/minillm";

export const device = {
  gpu: hf.device.gpu.replace("NVIDIA GeForce ", ""),
  vram: hf.device.vram_gb,
  bandwidth: bandwidth.copy_gb_per_s,
};

const q = quant.results;
const int8 = q["int8 w8a16"];
const paged = memory.results.paged;
const contiguous = memory.results.contiguous;
const top = batching.rows[batching.rows.length - 1];
const http = server.rows[server.rows.length - 1];

export const headline = {
  singleFp16: hf.results.minillm_fp16.single_tok_s,
  singleInt8: hf.results.minillm_int8.single_tok_s,
  continuous: top.continuous_tok_s,
  continuousConcurrency: top.concurrency,
  vsStatic: top.continuous_tok_s / top.static_tok_s,
  memoryGain: paged.peak_running / contiguous.peak_running,
  httpTokS: http.output_tok_s,
  httpConcurrency: http.concurrency,
};

export const decodeSteps = decode.step_latency.map((r) => ({
  context: r.context,
  naive: r.naive_ms,
  cached: r.cached_ms,
  graph: r.cuda_graph_ms,
}));

export const batchingRows = batching.rows.map((r) => ({
  concurrency: r.concurrency,
  static: r.static_tok_s,
  continuous: r.continuous_tok_s,
  staticUtil: r.static_utilization,
  continuousUtil: r.continuous_utilization,
}));

export const memoryResult = {
  budgetMb: memory.args.kv_gb * 1024,
  contiguous: { peak: contiguous.peak_running, waste: contiguous.mean_kv_waste, tokS: contiguous.tok_per_s },
  paged: { peak: paged.peak_running, waste: paged.mean_kv_waste, tokS: paged.tok_per_s, preemptions: paged.preemptions },
};

export const prefixResult = {
  promptTokens: prefix.prompt_tokens,
  off: prefix.results.off.ttft_ms_mean,
  on: prefix.results.on.ttft_ms_mean,
  hitRate: prefix.results.on.prefix_hit_rate,
};

export const quantResult = {
  fp16: { mb: q.fp16.weight_mb, ppl: q.fp16.perplexity, tokS: q.fp16.decode_tok_s_b1 },
  int8: { mb: int8.weight_mb, ppl: int8.perplexity, kl: int8.kl_vs_fp16, top1: int8.top1_agreement, tokS: int8.decode_tok_s_b1 },
};

export const hfRows = [
  { label: "HF generate", value: hf.results.hf_eager.single_tok_s, ours: false },
  { label: "HF static cache + torch.compile", value: hf.results.hf_static_compiled.single_tok_s ?? 0, ours: false },
  { label: "minillm fp16", value: hf.results.minillm_fp16.single_tok_s, ours: true },
  { label: "minillm INT8", value: hf.results.minillm_int8.single_tok_s, ours: true },
];

export const fmt = (n: number, digits = 0) =>
  n.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
