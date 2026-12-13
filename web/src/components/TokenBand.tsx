import { ScrollVelocity } from "./reactbits/ScrollVelocity/ScrollVelocity";
import { HUES } from "../lib/allocator";
import lines from "../lib/tokens.json";

function Line({ tokens, offset }: { tokens: { id: number; text: string }[]; offset: number }) {
  return (
    <span className="token-line">
      {tokens.map((t, i) => (
        <span className="tok" key={i} style={{ "--hue": HUES[(i + offset) % HUES.length] } as React.CSSProperties}>
          <span className="tok-text">{t.text.replace(/ /g, " ")}</span>
          <span className="tok-id">{t.id}</span>
        </span>
      ))}
    </span>
  );
}

export default function TokenBand() {
  return (
    <section className="token-band" aria-label="Two sentences split into the model's real tokens, with their token ids">
      <ScrollVelocity
        texts={lines.map((l, i) => <Line key={i} tokens={l} offset={i * 2} />)}
        velocity={28}
        numCopies={4}
        damping={40}
        stiffness={300}
        parallaxClassName="velocity-parallax"
        scrollerClassName="velocity-scroller"
        gap={56}
        skewWithVelocity={4}
        pauseOnHover
        fadeEdges
      />
    </section>
  );
}
