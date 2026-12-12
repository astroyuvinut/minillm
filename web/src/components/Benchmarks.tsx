import { useRef } from "react";
import CountUp from "./reactbits/CountUp/CountUp";
import { batchingRows, decodeSteps, fmt, headline, hfRows, prefixResult, quantResult } from "../lib/data";
import { gsap, useGSAP } from "../lib/motion";

type Bar = { name: string; value: number; ours?: boolean; unit: string; digits?: number };

function Bars({ rows, max }: { rows: Bar[]; max: number }) {
  return (
    <div>
      {rows.map((r) => (
        <div className={`bar-row${r.ours ? " ours" : ""}`} key={r.name}>
          <span className="name">{r.name}</span>
          <div className="bar-track">
            <div className={`bar-fill${r.ours ? " ours" : ""}`} style={{ width: `${Math.max(0.6, (r.value / max) * 100)}%` }} />
          </div>
          <span className="val">{fmt(r.value, r.digits ?? 0)} {r.unit}</span>
        </div>
      ))}
    </div>
  );
}

export default function Benchmarks() {
  const root = useRef<HTMLElement>(null);
  const contexts = decodeSteps.filter((r) => [64, 1024, 4096].includes(r.context));
  const decodeMax = Math.max(...contexts.map((r) => r.naive));
  const batchMax = Math.max(...batchingRows.map((r) => r.continuous));
  const hfMax = Math.max(...hfRows.map((r) => r.value));
  const { fp16, int8 } = quantResult;

  useGSAP(
    () => {
      const mm = gsap.matchMedia();
      mm.add("(prefers-reduced-motion: no-preference)", () => {
        gsap.utils.toArray<HTMLElement>(".card").forEach((card) => {
          gsap.from(card, { y: 24, opacity: 0, duration: 0.8, ease: "expo.out", scrollTrigger: { trigger: card, start: "top 88%" } });
          gsap.from(card.querySelectorAll(".bar-fill"), {
            scaleX: 0,
            duration: 1,
            ease: "expo.out",
            stagger: 0.05,
            scrollTrigger: { trigger: card, start: "top 75%" },
          });
        });
      });
      return () => mm.revert();
    },
    { scope: root },
  );

  return (
    <section className="section" id="benchmarks" ref={root}>
      <div className="page">
        <div className="section-head">
          <h2>Every number comes from a script in the repo.</h2>
          <p>
            The figures on this page are read straight from <span className="mono">bench/results</span> at build time.
            One command, <span className="mono">python bench/run_all.py</span>, regenerates all of them.
          </p>
        </div>

        <div className="bento">
          <article className="card span-7">
            <h3>Decode step latency</h3>
            <p className="card-sub">One step at batch 1, by context length. Lower is better.</p>
            <div className="bars">
              {contexts.map((r) => (
                <div key={r.context}>
                  <div className="bar-group-label">{fmt(r.context)} tokens of context</div>
                  <Bars
                    max={decodeMax}
                    rows={[
                      { name: "recompute", value: r.naive, unit: "ms", digits: 1 },
                      { name: "KV cache", value: r.cached, unit: "ms", digits: 1 },
                      { name: "CUDA graph", value: r.graph, unit: "ms", digits: 1, ours: true },
                    ]}
                  />
                </div>
              ))}
            </div>
            <p className="footnote">
              A decode step is ~1,100 small kernels, each costing ~44 µs to launch on this machine. Replaying one
              captured graph removes that overhead, and a paged attention kernel keeps long contexts flat.
            </p>
          </article>

          <article className="card span-5">
            <h3>Continuous batching</h3>
            <p className="card-sub">128 requests, 32 to 256 output tokens each.</p>
            <div className="big-compare">
              <span className="to num"><CountUp to={headline.vsStatic} decimals={1} trigger="view" />×</span>
              <span className="unit">static batching throughput at {headline.continuousConcurrency} concurrent</span>
            </div>
            <div className="bars">
              {batchingRows.map((r) => (
                <div key={r.concurrency}>
                  <div className="bar-group-label">{r.concurrency} concurrent</div>
                  <Bars
                    max={batchMax}
                    rows={[
                      { name: "static", value: r.static, unit: "tok/s" },
                      { name: "continuous", value: r.continuous, unit: "tok/s", ours: true },
                    ]}
                  />
                </div>
              ))}
            </div>
          </article>

          <article className="card span-4">
            <h3>Prefix caching</h3>
            <p className="card-sub">64 requests sharing a {prefixResult.promptTokens}-token system prompt.</p>
            <div className="big-compare">
              <span className="from num">{fmt(prefixResult.off)}</span>
              <span className="to num"><CountUp to={Math.round(prefixResult.on)} decimals={0} separator="," trigger="view" /></span>
              <span className="unit">ms to first token</span>
            </div>
            <dl className="kv-list">
              <div><dt>prompt tokens served from cache</dt><dd>{Math.round(prefixResult.hitRate * 100)}%</dd></div>
              <div><dt>speed-up</dt><dd>{(prefixResult.off / prefixResult.on).toFixed(1)}×</dd></div>
            </dl>
          </article>

          <article className="card span-4">
            <h3>INT8 weights</h3>
            <p className="card-sub">Per-channel INT8, dequantised inside a Triton matmul.</p>
            <div className="big-compare">
              <span className="from num">{fmt(fp16.mb)}</span>
              <span className="to num"><CountUp to={Math.round(int8.mb)} decimals={0} separator="," trigger="view" /></span>
              <span className="unit">MB of weights</span>
            </div>
            <dl className="kv-list">
              <div><dt>perplexity</dt><dd>{fp16.ppl.toFixed(3)} → {int8.ppl.toFixed(3)}</dd></div>
              <div><dt>top-1 agreement</dt><dd>{(int8.top1 * 100).toFixed(1)}%</dd></div>
              <div><dt>batch-1 decode</dt><dd>{fmt(fp16.tokS)} → {fmt(int8.tokS)} tok/s</dd></div>
            </dl>
          </article>

          <article className="card span-4">
            <h3>Against Hugging Face</h3>
            <p className="card-sub">Single request, 256 tokens, same GPU.</p>
            <div className="bars">
              <Bars max={hfMax} rows={hfRows.map((r) => ({ name: r.label.replace("HF static cache + torch.compile", "HF compiled"), value: r.value, unit: "tok/s", ours: r.ours }))} />
            </div>
            <p className="footnote">
              vLLM does not run on Windows, so the baseline is <span className="mono">transformers</span>, including its
              fastest mode: static cache with <span className="mono">torch.compile</span>.
            </p>
          </article>
        </div>
      </div>
    </section>
  );
}
