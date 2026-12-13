import { useRef, type ReactNode } from "react";
import { batchingRows, decodeSteps, fmt, headline, hfRows, prefixResult, quantResult } from "../lib/data";
import { gsap, useGSAP } from "../lib/motion";

type Bar = { name: string; value: number; ours?: boolean; unit: string; digits?: number };

function Bars({ rows, max, caption }: { rows: Bar[]; max: number; caption?: string }) {
  return (
    <div className="bar-group">
      {caption && <div className="bar-caption">{caption}</div>}
      {rows.map((r) => (
        <div className={`bar-row${r.ours ? " ours" : ""}`} key={r.name}>
          <span className="name">{r.name}</span>
          <div className="bar-track">
            <div className="bar-fill" style={{ width: `${Math.max(0.8, (r.value / max) * 100)}%` }} />
          </div>
          <span className="val">{fmt(r.value, r.digits ?? 0)} {r.unit}</span>
        </div>
      ))}
    </div>
  );
}

function Row({ title, sub, note, children }: { title: string; sub: string; note?: ReactNode; children: ReactNode }) {
  return (
    <article className="sheet-row">
      <div className="sheet-head">
        <h3>{title}</h3>
        <p className="sheet-sub">{sub}</p>
        {note && <p className="sheet-note">{note}</p>}
      </div>
      <div className="sheet-body">{children}</div>
    </article>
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
        gsap.utils.toArray<HTMLElement>(".sheet-row").forEach((row) => {
          gsap.from(row.querySelectorAll(".bar-fill"), {
            scaleX: 0,
            duration: 1.1,
            ease: "expo.out",
            stagger: 0.04,
            scrollTrigger: { trigger: row, start: "top 75%" },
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
            The figures on this page are read from <code>bench/results</code> when the site is built. Running{" "}
            <code>python bench/run_all.py</code> regenerates all of them.
          </p>
        </div>

        <div className="sheet">
          <Row
            title="Decode step latency"
            sub="One step at batch 1, by context length. Shorter is better."
            note="A decode step is about 1,100 small kernels, each costing about 44 µs to launch here. Replaying one captured CUDA graph removes that overhead, and the paged attention kernel keeps long contexts flat."
          >
            {contexts.map((r) => (
              <Bars
                key={r.context}
                caption={`${fmt(r.context)} tokens of context`}
                max={decodeMax}
                rows={[
                  { name: "Recompute", value: r.naive, unit: "ms", digits: 1 },
                  { name: "KV cache", value: r.cached, unit: "ms", digits: 1 },
                  { name: "CUDA graph", value: r.graph, unit: "ms", digits: 1, ours: true },
                ]}
              />
            ))}
          </Row>

          <Row
            title="Continuous batching"
            sub={`128 requests of 32 to 256 output tokens. At ${headline.continuousConcurrency} concurrent, ${headline.vsStatic.toFixed(1)}× the throughput of static batching.`}
          >
            {batchingRows.map((r) => (
              <Bars
                key={r.concurrency}
                caption={`${r.concurrency} concurrent`}
                max={batchMax}
                rows={[
                  { name: "Static", value: r.static, unit: "tok/s" },
                  { name: "Continuous", value: r.continuous, unit: "tok/s", ours: true },
                ]}
              />
            ))}
          </Row>

          <Row
            title="Prefix caching"
            sub={`64 requests sharing a ${prefixResult.promptTokens}-token system prompt.`}
            note={`${Math.round(prefixResult.hitRate * 100)}% of prompt tokens were served from cached blocks, ${(prefixResult.off / prefixResult.on).toFixed(1)}× faster to the first token.`}
          >
            <Bars
              caption="Mean time to first token"
              max={prefixResult.off}
              rows={[
                { name: "Cache off", value: prefixResult.off, unit: "ms" },
                { name: "Cache on", value: prefixResult.on, unit: "ms", ours: true },
              ]}
            />
          </Row>

          <Row
            title="INT8 weights"
            sub="Per-channel INT8, dequantised inside a Triton matmul."
            note={`Perplexity moves from ${fp16.ppl.toFixed(3)} to ${int8.ppl.toFixed(3)}, and ${(int8.top1 * 100).toFixed(1)}% of next-token predictions match fp16.`}
          >
            <Bars
              caption="Weight memory"
              max={fp16.mb}
              rows={[
                { name: "fp16", value: fp16.mb, unit: "MB" },
                { name: "INT8", value: int8.mb, unit: "MB", ours: true },
              ]}
            />
            <Bars
              caption="Batch-1 decode"
              max={Math.max(fp16.tokS, int8.tokS)}
              rows={[
                { name: "fp16", value: fp16.tokS, unit: "tok/s" },
                { name: "INT8", value: int8.tokS, unit: "tok/s", ours: true },
              ]}
            />
          </Row>

          <Row
            title="Against Hugging Face"
            sub="Single request, 256 tokens, same GPU."
            note={
              <>
                vLLM does not run on Windows, so the baseline is <code>transformers</code>, including its fastest mode:
                static cache with <code>torch.compile</code>.
              </>
            }
          >
            <Bars
              max={hfMax}
              rows={hfRows.map((r) => ({
                name: r.label.replace("HF static cache + torch.compile", "HF compiled"),
                value: r.value,
                unit: "tok/s",
                ours: r.ours,
              }))}
            />
          </Row>
        </div>
      </div>
    </section>
  );
}
