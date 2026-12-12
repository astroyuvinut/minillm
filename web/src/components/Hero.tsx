import { useEffect, useRef, useState } from "react";
import CountUp from "./reactbits/CountUp/CountUp";
import DecryptedText from "./reactbits/DecryptedText/DecryptedText";
import { ArrowRight, GitHubMark } from "./Icons";
import { REPO_URL, device, headline } from "../lib/data";
import { SplitText, gsap, useGSAP, useReducedMotion, useScrollTo } from "../lib/motion";

type Effect = (options: Record<string, unknown>) => { destroy: () => void };

function resolveEffect(mod: unknown): Effect | null {
  const candidates = [mod, (mod as { default?: unknown })?.default, ((mod as { default?: { default?: unknown } })?.default)?.default,
    (window as unknown as { VANTA?: { WAVES?: unknown } }).VANTA?.WAVES];
  return (candidates.find((c) => typeof c === "function") as Effect | undefined) ?? null;
}

function useVanta(target: React.RefObject<HTMLDivElement | null>, enabled: boolean) {
  const [ready, setReady] = useState(false);

  useEffect(() => {
    const el = target.current;
    if (!el || !enabled) return;
    const canvas = document.createElement("canvas");
    if (!(canvas.getContext("webgl2") || canvas.getContext("webgl"))) return;

    let effect: { destroy: () => void } | null = null;
    let disposed = false;
    let visible = false;
    const start = async () => {
      if (effect) return;
      const [THREE, mod] = await Promise.all([import("three"), import("vanta/dist/vanta.waves.min")]);
      const WAVES = resolveEffect(mod);
      if (!WAVES) return;
      if (disposed || !visible || effect) return;
      effect = WAVES({
        el,
        THREE,
        mouseControls: true,
        touchControls: false,
        gyroControls: false,
        scale: 1,
        scaleMobile: 1,
        color: 0x0c1014,
        shininess: 38,
        waveHeight: 14,
        waveSpeed: 0.45,
        zoom: 0.82,
      });
      requestAnimationFrame(() => setReady(true));
    };
    const stop = () => {
      effect?.destroy();
      effect = null;
      setReady(false);
    };
    const observer = new IntersectionObserver(
      ([entry]) => {
        visible = entry.isIntersecting;
        if (visible) start();
        else stop();
      },
      { rootMargin: "120px" },
    );
    observer.observe(el);
    return () => {
      disposed = true;
      observer.disconnect();
      stop();
    };
  }, [target, enabled]);

  return ready;
}

export default function Hero() {
  const root = useRef<HTMLElement>(null);
  const bg = useRef<HTMLDivElement>(null);
  const reduced = useReducedMotion();
  const ready = useVanta(bg, !reduced);
  const scrollTo = useScrollTo();

  useGSAP(
    () => {
      if (reduced) return;
      const split = SplitText.create(".hero h1", { type: "lines", mask: "lines", linesClass: "line" });
      const tl = gsap.timeline({ defaults: { ease: "expo.out" } });
      tl.from(split.lines, { yPercent: 110, duration: 1.1, stagger: 0.08 }, 0.1)
        .from(".hero-lede", { y: 16, opacity: 0, duration: 0.9 }, 0.4)
        .from(".hero-actions > *", { y: 12, opacity: 0, duration: 0.8, stagger: 0.06 }, 0.5)
        .from(".hero-stats", { opacity: 0, duration: 0.9 }, 0.65)
        .from(".hero-stat", { y: 12, opacity: 0, duration: 0.8, stagger: 0.06 }, 0.7);
      gsap.to(".hero-content", {
        yPercent: -8,
        opacity: 0.25,
        ease: "none",
        scrollTrigger: { trigger: root.current, start: "top top", end: "bottom top", scrub: true },
      });
      return () => split.revert();
    },
    { scope: root, dependencies: [reduced] },
  );

  const stats = [
    { value: headline.singleFp16, unit: "tok/s", label: "single request, fp16" },
    { value: headline.singleInt8, unit: "tok/s", label: "single request, INT8 weights" },
    { value: headline.continuous, unit: "tok/s", label: `${headline.continuousConcurrency} concurrent requests, continuous batching` },
    { value: headline.memoryGain, unit: "×", label: "more requests in the same KV memory", decimals: 1 },
  ];

  return (
    <section className="hero" id="top" ref={root}>
      <div className={`hero-bg${ready ? " ready" : ""}`} ref={bg} aria-hidden="true" />
      <div className="page hero-content">
        <div className="eyebrow">
          <span className="dot" />
          <DecryptedText
            text="An LLM inference engine, written from scratch"
            animateOn="view"
            sequential
            speed={28}
            revealDirection="start"
            characters="abcdefghijklmnopqrstuvwxyz01"
          />
        </div>
        <h1>
          Every token, accounted for.
        </h1>
        <p className="hero-lede">
          Paged memory, continuous batching and custom kernels, measured on one {device.vram} GB laptop GPU.
        </p>
        <div className="hero-actions">
          <button type="button" className="btn btn-primary" onClick={() => scrollTo("#console")}>
            Try the live engine <ArrowRight />
          </button>
          <a className="btn" href={REPO_URL} target="_blank" rel="noreferrer">
            <GitHubMark /> Read the source
          </a>
        </div>
        <div className="hero-stats">
          {stats.map((s) => (
            <div className="hero-stat" key={s.label}>
              <div className="value num">
                <CountUp to={s.value} decimals={s.decimals ?? 0} separator="," duration={2.2} trigger="view" />
                <small>{s.unit}</small>
              </div>
              <div className="label">{s.label}</div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
