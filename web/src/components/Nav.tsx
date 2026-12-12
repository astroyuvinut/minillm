import { useEffect, useState } from "react";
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
        <a className="brand" href="#top" onClick={(e) => { e.preventDefault(); scrollTo("#top"); }}>
          <span className="brand-mark" aria-hidden="true"><span /><span /><span /><span /></span>
          minillm
        </a>
        <nav className="nav-links" aria-label="Sections">
          {LINKS.map(([href, label]) => (
            <button key={href} type="button" onClick={() => scrollTo(href)}>{label}</button>
          ))}
          <a href={REPO_URL} target="_blank" rel="noreferrer" aria-label="Source on GitHub"><GitHubMark /></a>
          <button type="button" className="nav-cta" onClick={() => scrollTo("#console")}>Live console</button>
        </nav>
      </div>
    </header>
  );
}
