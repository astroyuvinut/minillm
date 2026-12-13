import CountUp from "./reactbits/CountUp/CountUp";
import { REPO_URL, fmt, headline, memoryResult } from "../lib/data";

const SOURCE = `${REPO_URL}/blob/main/bench/results`;

export default function Proof() {
  const rows = [
    {
      value: headline.singleFp16,
      decimals: 0,
      unit: "tok/s",
      text: `One request decoding with fp16 weights. With INT8 weights the same request runs at ${fmt(headline.singleInt8)}.`,
      file: "hf_comparison.json",
    },
    {
      value: headline.continuous,
      decimals: 0,
      unit: "tok/s",
      text: `${headline.continuousConcurrency} requests at once with continuous batching, ${headline.vsStatic.toFixed(1)}× what static batching manages on the same GPU.`,
      file: "batching.json",
    },
    {
      value: headline.memoryGain,
      decimals: 1,
      unit: "×",
      text: `as many requests fit in the same ${fmt(memoryResult.budgetMb)} MB of KV cache once memory is handed out in blocks instead of reserved up front.`,
      file: "memory.json",
    },
  ];

  return (
    <section className="proof" aria-label="Headline results">
      <div className="page">
        {rows.map((r) => (
          <div className="proof-row" key={r.file}>
            <div className="proof-figure">
              <CountUp to={r.value} decimals={r.decimals} separator="," trigger="view" mode="roll" />
              <span className="proof-unit">{r.unit}</span>
            </div>
            <div className="proof-text">
              <p>{r.text}</p>
              <a className="cursor-target" href={`${SOURCE}/${r.file}`} target="_blank" rel="noreferrer">
                bench/results/{r.file}
              </a>
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}
