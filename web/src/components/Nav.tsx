import { useEffect, useState } from "react";
import Magnet from "./reactbits/Magnet/Magnet";
import { HUES } from "../lib/allocator";
import { REPO_URL } from "../lib/data";
import { useScrollTo } from "../lib/motion";
import { GitHubMark } from "./Icons";

const LINKS = [
  ["#pipeline", "Engine"],
  ["#memory", "Memory"],
  ["#benchmarks", "Benchmarks"],
] as const;

export default function Nav() {
  const [scrolled, setScrolled] = useState(false);
  const scrollTo = useScrollTo();

  useEffect(() => {
    const update = () => setScrolled(window.scrollY > 24);
    update();
    window.addEventListener("scroll", update, { passive: true });
    return () => window.removeEventListener("scroll", update);
  }, []);

  return (
    <header className={`nav${scrolled ? " scrolled" : ""}`}>
      <div className="page nav-inner">
        <a className="brand cursor-target" href="#top" onClick={(e) => { e.preventDefault(); scrollTo("#top"); }}>
          <span className="brand-mark" aria-hidden="true">
            {HUES.map((h) => <span key={h} style={{ background: h }} />)}
          </span>
          minillm
        </a>
        <nav className="nav-links" aria-label="Sections">
          {LINKS.map(([href, label]) => (
            <button key={href} type="button" className="cursor-target" onClick={() => scrollTo(href)}>{label}</button>
          ))}
          <a className="cursor-target" href={REPO_URL} target="_blank" rel="noreferrer" aria-label="Source on GitHub"><GitHubMark /></a>
          <Magnet padding={40} magnetStrength={3} maxOffset={10}>
            <button type="button" className="nav-cta cursor-target" onClick={() => scrollTo("#console")}>Try it live</button>
          </Magnet>
        </nav>
      </div>
    </header>
  );
}
