import { useRef } from "react";
import SpotlightCard from "./reactbits/SpotlightCard/SpotlightCard";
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
      ["32-token chunk", "55 → 5.6 ms"],
      ["graphs", "chunk × key-width buckets"],
      ["mask", "same segment, not future"],
    ],
  },
  {
    title: "Decode",
    body: "One CUDA graph replays the whole batched step. A Triton kernel reads keys and values straight from the paged pool and splits long contexts across thread blocks.",
    spec: [
      ["step, 4k context", "10.6 → 4.9 ms"],
      ["launches per step", "~1,100 → 1"],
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
        gsap.to(".pipeline-progress span", {
          scaleX: 1,
          ease: "none",
          scrollTrigger: { trigger: ".pipeline-pin", start: "top top", end: () => `+=${Math.max(0, distance())}`, scrub: true },
        });
        gsap.from(".stage", {
          opacity: 0.35,
          stagger: 0.12,
          ease: "power2.out",
          scrollTrigger: { trigger: ".pipeline-pin", start: "top 70%", end: "top top", scrub: true },
        });
        return () => tween.kill();
      });
      mm.add("(max-width: 960px) and (prefers-reduced-motion: no-preference)", () => {
        gsap.utils.toArray<HTMLElement>(".stage").forEach((el) =>
          gsap.from(el, { y: 24, opacity: 0, duration: 0.8, ease: "expo.out", scrollTrigger: { trigger: el, start: "top 88%" } }),
        );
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
              <SpotlightCard key={s.title} className="stage" spotlightColor="rgba(197, 244, 103, 0.22)" intensity={0.5} borderGlow={0.5} grain={0.06}>
                <div className="stage-index">
                  <span><b>{String(i + 1).padStart(2, "0")}</b> / 05</span>
                </div>
                <h3>{s.title}</h3>
                <p>{s.body}</p>
                <ul>
                  {s.spec.map(([k, v]) => (
                    <li key={k}><span>{k}</span><span>{v}</span></li>
                  ))}
                </ul>
              </SpotlightCard>
            ))}
          </div>
          <div className="pipeline-progress" aria-hidden="true"><span /></div>
        </div>
      </div>
    </section>
  );
}
