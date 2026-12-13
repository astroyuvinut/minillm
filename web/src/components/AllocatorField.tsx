import { useEffect, useRef, useState } from "react";
import { Allocator, BLOCK_TOKENS } from "../lib/allocator";
import { fmt } from "../lib/data";
import { useReducedMotion } from "../lib/motion";

const STEPS_PER_SECOND = 22;
const FADE_MS = 520;
const FLASH_MS = 700;

type Readout = { running: number; waiting: number; used: number; size: number; preemptions: number };
type Tip = { x: number; y: number; id: number; tokens: number; blocks: number; hue: string } | null;

function geometry(width: number) {
  const cell = width < 640 ? 13 : width < 1100 ? 16 : 19;
  const gap = width < 640 ? 3 : 4;
  return { cell, gap, pitch: cell + gap };
}

export default function AllocatorField({ onReadout }: { onReadout: (r: Readout) => void }) {
  const host = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const reduced = useReducedMotion();
  const [tip, setTip] = useState<Tip>(null);
  const readoutRef = useRef(onReadout);
  readoutRef.current = onReadout;

  useEffect(() => {
    const el = host.current;
    const cv = canvas.current;
    if (!el || !cv) return;
    const ctx = cv.getContext("2d");
    if (!ctx) return;

    let sim: Allocator;
    let cols = 0;
    let rows = 0;
    let geo = geometry(el.clientWidth);
    let raf = 0;
    let visible = true;
    let last = performance.now();
    let acc = 0;
    let lastReadout = 0;
    let hover = -1;
    let pointer: { x: number; y: number } | null = null;

    const build = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = el.clientWidth;
      const h = el.clientHeight;
      geo = geometry(w);
      cols = Math.max(8, Math.floor((w + geo.gap) / geo.pitch));
      rows = Math.max(6, Math.floor((h + geo.gap) / geo.pitch));
      cv.width = Math.round(w * dpr);
      cv.height = Math.round(h * dpr);
      cv.style.width = `${w}px`;
      cv.style.height = `${h}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      sim = new Allocator(cols * rows);
      sim.warm(900);
    };

    const origin = () => {
      const w = el.clientWidth;
      const h = el.clientHeight;
      return { ox: Math.floor((w - (cols * geo.pitch - geo.gap)) / 2), oy: Math.floor((h - (rows * geo.pitch - geo.gap)) / 2) };
    };

    const blockAt = (x: number, y: number) => {
      const { ox, oy } = origin();
      const c = Math.floor((x - ox) / geo.pitch);
      const r = Math.floor((y - oy) / geo.pitch);
      if (c < 0 || r < 0 || c >= cols || r >= rows) return -1;
      if ((x - ox) % geo.pitch > geo.cell || (y - oy) % geo.pitch > geo.cell) return -1;
      return r * cols + c;
    };

    const draw = (now: number) => {
      const w = el.clientWidth;
      const h = el.clientHeight;
      ctx.clearRect(0, 0, w, h);
      const { ox, oy } = origin();
      const focus = hover >= 0 ? sim.owner[hover] : -1;
      const { cell } = geo;
      for (let i = 0; i < sim.size; i++) {
        const x = ox + (i % cols) * geo.pitch;
        const y = oy + Math.floor(i / cols) * geo.pitch;
        const id = sim.owner[i];
        if (id < 0) {
          const since = now - sim.freedAt[i];
          ctx.globalAlpha = 1;
          ctx.fillStyle = "rgba(160, 165, 230, 0.06)";
          ctx.fillRect(x, y, cell, cell);
          if (since < FADE_MS) {
            ctx.globalAlpha = (1 - since / FADE_MS) * 0.6;
            ctx.fillStyle = sim.freedHue[i];
            ctx.fillRect(x, y, cell, cell);
          }
          continue;
        }
        const req = sim.request(id);
        if (!req) continue;
        const dim = focus >= 0 ? (id === focus ? 1.6 : 0.35) : 1;
        const flash = Math.max(0, 1 - (now - req.bornAt) / FLASH_MS);
        const lastBlock = req.blocks[req.blocks.length - 1] === i;
        const filled = lastBlock ? (req.tokens - (req.blocks.length - 1) * BLOCK_TOKENS) / BLOCK_TOKENS : 1;
        ctx.globalAlpha = Math.min(1, 0.1 * dim);
        ctx.fillStyle = req.hue;
        ctx.fillRect(x, y, cell, cell);
        ctx.globalAlpha = Math.min(1, (req.shade * 0.55 + flash * 0.45) * dim);
        const fh = Math.max(1, Math.round(cell * Math.min(1, filled)));
        ctx.fillRect(x, y + cell - fh, cell, fh);
        if (focus === id) {
          ctx.globalAlpha = 1;
          ctx.strokeStyle = "#eceaf7";
          ctx.lineWidth = 1;
          ctx.strokeRect(x - 1.5, y - 1.5, cell + 3, cell + 3);
        }
      }
      ctx.globalAlpha = 1;
    };

    const updateTip = () => {
      if (!pointer || hover < 0) {
        setTip(null);
        return;
      }
      const req = sim.request(sim.owner[hover]);
      if (!req) {
        setTip(null);
        return;
      }
      setTip({ x: pointer.x, y: pointer.y, id: req.id, tokens: req.tokens, blocks: req.blocks.length, hue: req.hue });
    };

    const report = (now: number, force = false) => {
      if (!force && now - lastReadout < 250) return;
      lastReadout = now;
      readoutRef.current({ running: sim.running.size, waiting: sim.waiting.length, used: sim.used, size: sim.size, preemptions: sim.preemptions });
      updateTip();
    };

    const frame = (now: number) => {
      raf = 0;
      if (!visible || document.hidden) return;
      const dt = Math.min(100, now - last);
      last = now;
      if (!reduced) {
        acc += dt;
        const interval = 1000 / STEPS_PER_SECOND;
        while (acc >= interval) {
          sim.step(now);
          acc -= interval;
        }
      }
      draw(now);
      report(now);
      if (!reduced) raf = requestAnimationFrame(frame);
    };

    const kick = () => {
      if (!raf && visible && !document.hidden) {
        last = performance.now();
        raf = requestAnimationFrame(frame);
      }
    };

    const local = (e: PointerEvent) => {
      const rect = cv.getBoundingClientRect();
      return { x: e.clientX - rect.left, y: e.clientY - rect.top };
    };

    const onMove = (e: PointerEvent) => {
      if (e.pointerType === "touch") return;
      pointer = local(e);
      const next = blockAt(pointer.x, pointer.y);
      if (next >= 0 && sim.owner[next] < 0) hover = -1;
      else hover = next;
      if (reduced) draw(performance.now());
      updateTip();
    };

    const onLeave = () => {
      pointer = null;
      hover = -1;
      setTip(null);
      if (reduced) draw(performance.now());
    };

    const onClick = (e: PointerEvent) => {
      const now = performance.now();
      const prompt = 320 + Math.floor(Math.random() * 520);
      sim.submit(prompt, prompt + 260, now, true);
      sim.step(now);
      const p = local(e);
      const req = [...sim.running.values()].sort((a, b) => b.bornAt - a.bornAt)[0];
      if (req && e.pointerType !== "touch") {
        hover = req.blocks[0] ?? -1;
        pointer = p;
      }
      draw(now);
      report(now, true);
      kick();
    };

    build();
    draw(performance.now());
    report(performance.now(), true);

    const resize = new ResizeObserver(() => {
      build();
      draw(performance.now());
      report(performance.now(), true);
    });
    resize.observe(el);
    const io = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      if (visible) kick();
    });
    io.observe(el);
    const onVisibility = () => kick();
    document.addEventListener("visibilitychange", onVisibility);
    cv.addEventListener("pointermove", onMove);
    cv.addEventListener("pointerleave", onLeave);
    cv.addEventListener("pointerup", onClick);
    kick();

    return () => {
      cancelAnimationFrame(raf);
      resize.disconnect();
      io.disconnect();
      document.removeEventListener("visibilitychange", onVisibility);
      cv.removeEventListener("pointermove", onMove);
      cv.removeEventListener("pointerleave", onLeave);
      cv.removeEventListener("pointerup", onClick);
    };
  }, [reduced]);

  return (
    <div className="field" ref={host}>
      <canvas
        ref={canvas}
        role="img"
        aria-label="Simulation of a paged KV cache: requests claim 16-token blocks as they generate and return them when they finish. Click to send a request."
      />
      {tip && (
        <div className="field-tip" style={{ transform: `translate(${tip.x + 18}px, ${tip.y + 18}px)` }}>
          <i style={{ background: tip.hue }} />
          <span>
            Request {tip.id} holds {fmt(tip.tokens)} tokens in {tip.blocks} {tip.blocks === 1 ? "block" : "blocks"}
          </span>
        </div>
      )}
    </div>
  );
}
