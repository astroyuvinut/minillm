import { useRef, useState } from "react";
import AllocatorField from "./AllocatorField";
import Magnet from "./reactbits/Magnet/Magnet";
import VariableProximity from "./reactbits/VariableProximity/VariableProximity";
import { GitHubMark } from "./Icons";
import { REPO_URL, device, fmt } from "../lib/data";
import { gsap, useGSAP, useScrollTo } from "../lib/motion";

type Readout = { running: number; waiting: number; used: number; size: number; preemptions: number };

export default function Hero() {
  const root = useRef<HTMLElement>(null);
  const scrollTo = useScrollTo();
  const [readout, setReadout] = useState<Readout | null>(null);

  useGSAP(
    () => {
      const mm = gsap.matchMedia();
      mm.add("(prefers-reduced-motion: no-preference)", () => {
        const tl = gsap.timeline({ defaults: { ease: "expo.out" } });
        tl.from(".field", { clipPath: "inset(0 0 100% 0)", duration: 1.4, ease: "power4.inOut" })
          .from(".hero h1", { y: 48, opacity: 0, duration: 1.1 }, 0.5)
          .from(".hero-lede, .hero-actions, .hero-readout", { opacity: 0, y: 12, duration: 0.8, stagger: 0.08 }, 0.9);
      });
      return () => mm.revert();
    },
    { scope: root },
  );

  const share = readout ? readout.used / Math.max(1, readout.size) : 0;

  return (
    <section className="hero" id="top" ref={root}>
      <AllocatorField onReadout={setReadout} />
      <div className="page hero-copy">
        <h1>
          <VariableProximity
            label="Every token, accounted for."
            fromFontVariationSettings="'wght' 780, 'wdth' 125"
            toFontVariationSettings="'wght' 900, 'wdth' 62"
            containerRef={root}
            radius={190}
            falloff="gaussian"
            smoothing={0.18}
          />
        </h1>
        <p className="hero-lede">
          minillm is an LLM inference engine I wrote from scratch: paged KV cache, continuous batching, CUDA graphs and
          Triton kernels, measured on one {device.vram} GB laptop GPU.
        </p>
        <div className="hero-actions">
          <Magnet padding={60} magnetStrength={3} maxOffset={14}>
            <button type="button" className="btn btn-solid cursor-target" onClick={() => scrollTo("#console")}>
              Try the live engine
            </button>
          </Magnet>
          <Magnet padding={60} magnetStrength={3} maxOffset={14}>
            <a className="btn btn-line cursor-target" href={REPO_URL} target="_blank" rel="noreferrer">
              <GitHubMark /> Read the source
            </a>
          </Magnet>
        </div>
      </div>
      <aside className="hero-readout" aria-live="off">
        <p className="readout-title">The field behind this text is the engine’s memory, simulated.</p>
        <p>
          {readout ? (
            <>
              <b>{fmt(readout.running)}</b> requests share <b>{fmt(readout.used)}</b> of {fmt(readout.size)} blocks ({Math.round(share * 100)}%).
              {readout.waiting > 0 && <> {fmt(readout.waiting)} waiting.</>}
            </>
          ) : (
            "Starting the simulation."
          )}
        </p>
        <p className="readout-hint hint-pointer">Hover a block to see who owns it. Click to send a request.</p>
        <p className="readout-hint hint-touch">Tap the field to send a request.</p>
      </aside>
    </section>
  );
}
