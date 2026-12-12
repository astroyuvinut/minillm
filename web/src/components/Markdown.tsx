import type { ReactNode } from "react";

function inline(text: string, key: string): ReactNode[] {
  const out: ReactNode[] = [];
  const pattern = /(`[^`\n]+`|\*\*[^*\n]+\*\*)/g;
  let last = 0;
  let i = 0;
  for (const match of text.matchAll(pattern)) {
    const start = match.index ?? 0;
    if (start > last) out.push(text.slice(last, start));
    const token = match[0];
    out.push(
      token.startsWith("`")
        ? <code key={`${key}-${i++}`}>{token.slice(1, -1)}</code>
        : <strong key={`${key}-${i++}`}>{token.slice(2, -2)}</strong>,
    );
    last = start + token.length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

function blocks(text: string, key: string): ReactNode[] {
  const out: ReactNode[] = [];
  const lines = text.split("\n");
  let list: { ordered: boolean; items: string[] } | null = null;
  let para: string[] = [];

  const flushPara = () => {
    if (para.length) out.push(<p key={`${key}-p${out.length}`}>{inline(para.join("\n"), `${key}-p${out.length}`)}</p>);
    para = [];
  };
  const flushList = () => {
    if (!list) return;
    const items = list.items.map((item, j) => <li key={j}>{inline(item, `${key}-l${out.length}-${j}`)}</li>);
    out.push(list.ordered ? <ol key={`${key}-o${out.length}`}>{items}</ol> : <ul key={`${key}-u${out.length}`}>{items}</ul>);
    list = null;
  };

  for (const line of lines) {
    const heading = /^(#{1,4})\s+(.*)$/.exec(line);
    const bullet = /^\s*[-*]\s+(.*)$/.exec(line);
    const numbered = /^\s*\d+[.)]\s+(.*)$/.exec(line);
    if (heading) {
      flushPara();
      flushList();
      out.push(<h4 key={`${key}-h${out.length}`}>{inline(heading[2], `${key}-h${out.length}`)}</h4>);
    } else if (bullet || numbered) {
      flushPara();
      const ordered = Boolean(numbered);
      if (list && list.ordered !== ordered) flushList();
      list ??= { ordered, items: [] };
      list.items.push((bullet ?? numbered)![1]);
    } else if (line.trim() === "") {
      flushPara();
      flushList();
    } else {
      flushList();
      para.push(line);
    }
  }
  flushPara();
  flushList();
  return out;
}

export default function Markdown({ text }: { text: string }) {
  const parts = text.split(/```/);
  return (
    <div className="md">
      {parts.map((part, i) => {
        if (i % 2 === 0) return blocks(part, `b${i}`);
        const newline = part.indexOf("\n");
        const lang = newline >= 0 ? part.slice(0, newline).trim() : "";
        const code = newline >= 0 ? part.slice(newline + 1) : part;
        return (
          <pre key={`c${i}`} data-lang={lang || undefined}>
            <code>{code.replace(/\n$/, "")}</code>
          </pre>
        );
      })}
    </div>
  );
}
