import { useRef } from "react";
import { device, fmt } from "../lib/data";
import { ScrollTrigger, gsap, useGSAP } from "../lib/motion";

const STAGES = [
  {
    title: "Admit",
    body: "The prompt is tokenized and queued. Full 16-token blocks are hashed against everything already in the cache, so a shared system prompt is never computed twice.",
    spec: [
      ["block size", "16 tokens"],
      ["prefix match", "chained block hashes"],
      ["eviction", "LRU over freed blocks"],
    ],
  },
  {
    title: "Schedule",
    body: "Every step decodes all running requests first, then fills the rest of the budget with prefill. When memory runs out, the newest request is preempted and recomputed later.",
    spec: [
      ["policy", "decode first"],
      ["prefill budget", "512 tokens per step"],
      ["preemption", "recompute"],
    ],
  },
  {
    title: "Prefill",
    body: "Chunks from several prompts are packed into one row with a segment-aware causal mask, then replayed from a CUDA graph chosen by chunk length and key width.",
    spec: [
      ["32-token chunk", "55 ms down to 5.6"],
      ["graphs", "chunk × key-width buckets"],
      ["mask", "same segment, not future"],
    ],
  },
  {
    title: "Decode",
    body: "One CUDA graph replays the whole batched step. A Triton kernel reads keys and values straight from the paged pool and splits long contexts across thread blocks.",
    spec: [
      ["step, 4k context", "10.6 ms down to 4.9"],
      ["launches per step", "about 1,100 down to 1"],
      ["weights", "fp16 or fused INT8"],
    ],
  },
  {
    title: "Stream",
    body: "Tokens leave the engine thread once per step and are detokenized incrementally: never half a UTF-8 character, never part of a stop string. A disconnect frees the request’s blocks.",
    spec: [
      ["protocol", "OpenAI chat, SSE"],
      ["overload", "429, bounded queue"],
      ["metrics", "Prometheus /metrics"],
    ],
  },
];

export default function Pipeline() {
  const root = useRef<HTMLElement>(null);

  useGSAP(
    () => {
      const mm = gsap.matchMedia();
      mm.add("(min-width: 961px) and (prefers-reduced-motion: no-preference)", () => {
        const track = root.current!.querySelector<HTMLElement>(".pipeline-track")!;
        const distance = () => track.scrollWidth - track.parentElement!.clientWidth;
        const tween = gsap.to(track, {
          x: () => -Math.max(0, distance()),
          ease: "none",
          scrollTrigger: {
            trigger: ".pipeline-pin",
            start: "top top",
            end: () => `+=${Math.max(0, distance())}`,
            pin: true,
            scrub: 0.6,
            invalidateOnRefresh: true,
          },
        });
        const cells = gsap.utils.toArray<HTMLElement>(".pipeline-progress i");
        ScrollTrigger.create({
          trigger: ".pipeline-pin",
          start: "top top",
          end: () => `+=${Math.max(0, distance())}`,
          onUpdate: (self) => {
            const lit = Math.round(self.progress * cells.length);
            cells.forEach((c, i) => c.classList.toggle("on", i < lit));
          },
        });
        return () => tween.kill();
      });
      ScrollTrigger.refresh();
      return () => mm.revert();
    },
    { scope: root },
  );

  return (
    <section className="section pipeline" id="pipeline" ref={root}>
      <div className="pipeline-pin">
        <div className="page section-head">
          <h2>Five stages, one engine step at a time.</h2>
          <p>
            Each stage is my own implementation, checked token-for-token against a reference model before it was
            allowed to get faster. Timings are from an {device.gpu} with {fmt(device.bandwidth)} GB/s of memory
            bandwidth.
          </p>
        </div>
        <div className="page">
          <div className="pipeline-track">
            {STAGES.map((s, i) => (
              <article key={s.title} className="stage">
                <div className="stage-index" aria-hidden="true">{i + 1}</div>
                <h3>{s.title}</h3>
                <p>{s.body}</p>
                <ul>
                  {s.spec.map(([k, v]) => (
                    <li key={k}><span>{k}</span><span>{v}</span></li>
                  ))}
                </ul>
              </article>
            ))}
          </div>
          <div className="pipeline-progress" aria-hidden="true">
            {Array.from({ length: 16 }, (_, i) => <i key={i} />)}
            <span>one block, sixteen tokens</span>
          </div>
        </div>
      </div>
    </section>
  );
}
