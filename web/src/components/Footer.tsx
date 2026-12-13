import { REPO_URL } from "../lib/data";

export default function Footer() {
  return (
    <footer className="footer">
      <div className="page footer-inner">
        <p>minillm is an LLM inference engine written from scratch in PyTorch and Triton.</p>
        <nav aria-label="Footer">
          <a className="cursor-target" href={REPO_URL} target="_blank" rel="noreferrer">Source</a>
          <a className="cursor-target" href={`${REPO_URL}/blob/main/notes/NOTES.md`} target="_blank" rel="noreferrer">Engineering notes</a>
          <a className="cursor-target" href={`${REPO_URL}/tree/main/bench`} target="_blank" rel="noreferrer">Benchmarks</a>
        </nav>
      </div>
    </footer>
  );
}
