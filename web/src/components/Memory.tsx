import { useMemo, useRef } from "react";
import CountUp from "./reactbits/CountUp/CountUp";
import { fmt, memoryResult } from "../lib/data";
import { gsap, useGSAP } from "../lib/motion";

const COLS = 24;
const ROWS = 16;
const CELLS = COLS * ROWS;

type Cell = { state: "free" | "used" | "reserved"; shade: number };

function rng(seed: number) {
  return () => {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    return seed / 4294967296;
  };
}

function contiguousLayout(requests: number, waste: number): Cell[] {
  const rand = rng(7);
  const reserve = Math.floor(CELLS / requests);
  const cells: Cell[] = Array.from({ length: CELLS }, () => ({ state: "free", shade: 1 }));
  for (let r = 0; r < requests; r++) {
    const used = Math.max(2, Math.round(reserve * (1 - waste) * (0.55 + rand() * 0.9)));
    const shade = 0.5 + rand() * 0.5;
    for (let i = 0; i < reserve; i++) {
      cells[r * reserve + i] = { state: i < Math.min(used, reserve) ? "used" : "reserved", shade };
    }
  }
  return cells;
}

function pagedLayout(requests: number, waste: number): Cell[] {
  const rand = rng(11);
  const usable = CELLS - 6;
  const reserved = Math.round(usable * waste);
  const owners = Array.from({ length: usable }, (_, i) => i % requests);
  for (let i = owners.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [owners[i], owners[j]] = [owners[j], owners[i]];
  }
  const shades = Array.from({ length: requests }, () => 0.45 + rand() * 0.55);
  const cells: Cell[] = owners.map((o) => ({ state: "used", shade: shades[o] }));
  for (let k = 0; k < reserved; k++) cells[Math.floor(rand() * cells.length)].state = "reserved";
  while (cells.length < CELLS) cells.push({ state: "free", shade: 1 });
  return cells;
}

function Grid({ cells, label }: { cells: Cell[]; label: string }) {
  return (
    <div className="blocks" role="img" aria-label={label}>
      {cells.map((c, i) => (
        <span key={i} className={`block ${c.state}`} style={c.state === "used" ? { opacity: c.shade } : undefined} />
      ))}
    </div>
  );
}

export default function Memory() {
  const root = useRef<HTMLElement>(null);
  const { contiguous, paged, budgetMb } = memoryResult;
  const contiguousCells = useMemo(() => contiguousLayout(contiguous.peak, contiguous.waste), [contiguous]);
  const pagedCells = useMemo(() => pagedLayout(paged.peak, paged.waste), [paged]);

  useGSAP(
    () => {
      const mm = gsap.matchMedia();
      mm.add("(prefers-reduced-motion: no-preference)", () => {
        gsap.from(".memory-panel", {
          y: 24,
          opacity: 0,
          duration: 0.8,
          ease: "expo.out",
          stagger: 0.12,
          scrollTrigger: { trigger: ".memory-grid", start: "top 80%" },
        });
        root.current!.querySelectorAll<HTMLElement>(".memory-panel").forEach((panel, i) => {
          gsap.from(panel.querySelectorAll(".block.used, .block.reserved"), {
            scale: 0.2,
            autoAlpha: 0,
            duration: 0.5,
            ease: "power3.out",
            stagger: { amount: 1.6, from: i === 0 ? "start" : "random" },
            scrollTrigger: { trigger: panel, start: "top 70%" },
          });
        });
      });
      return () => mm.revert();
    },
    { scope: root },
  );

  return (
    <section className="section" id="memory" ref={root}>
      <div className="page">
        <div className="section-head">
          <h2>Memory is the bottleneck. So stop reserving it.</h2>
          <p>
            Reserving prompt plus max tokens up front leaves most of the cache empty but unusable. A paged pool
            allocates 16-token blocks as tokens are produced. Same {fmt(budgetMb)} MB of KV memory, same 128 requests:
          </p>
        </div>
        <div className="memory-grid">
          <article className="memory-panel bad">
            <header>
              <h3>Contiguous</h3>
              <span>reserve prompt + max_tokens</span>
            </header>
            <Grid cells={contiguousCells} label={`Contiguous allocation: ${contiguous.peak} requests fit, ${Math.round(contiguous.waste * 100)}% reserved but unused`} />
            <div className="memory-stats">
              <div><div className="value num">{contiguous.peak}</div><div className="label">peak concurrent</div></div>
              <div><div className="value num hl"><CountUp to={contiguous.waste * 100} decimals={0} suffix="%" trigger="view" /></div><div className="label">reserved, unused</div></div>
              <div><div className="value num">{fmt(contiguous.tokS)}</div><div className="label">tok/s</div></div>
            </div>
          </article>
          <article className="memory-panel good">
            <header>
              <h3>Paged</h3>
              <span>allocate blocks on demand</span>
            </header>
            <Grid cells={pagedCells} label={`Paged allocation: ${paged.peak} requests fit, ${(paged.waste * 100).toFixed(1)}% reserved but unused`} />
            <div className="memory-stats">
              <div><div className="value num hl"><CountUp to={paged.peak} decimals={0} trigger="view" /></div><div className="label">peak concurrent</div></div>
              <div><div className="value num"><CountUp to={paged.waste * 100} decimals={1} suffix="%" trigger="view" /></div><div className="label">reserved, unused</div></div>
              <div><div className="value num">{fmt(paged.tokS)}</div><div className="label">tok/s</div></div>
            </div>
          </article>
        </div>
        <div className="legend">
          <span><i style={{ background: "var(--accent)" }} />holding tokens, shade = request</span>
          <span><i className="block reserved" style={{ display: "inline-block" }} />reserved but empty</span>
          <span><i style={{ background: "var(--fill-2)" }} />free</span>
          <span>When the paged pool fills, the newest request is preempted and recomputed. It happened {paged.preemptions} times in this run; outputs stay token-identical.</span>
        </div>
      </div>
    </section>
  );
}
