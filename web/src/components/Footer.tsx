import { REPO_URL } from "../lib/data";

export default function Footer() {
  return (
    <footer className="footer">
      <div className="page footer-inner">
        <span>minillm · an LLM inference engine written from scratch in PyTorch and Triton</span>
        <nav aria-label="Footer">
          <a href={REPO_URL} target="_blank" rel="noreferrer">Source</a>
          <a href={`${REPO_URL}/blob/main/notes/NOTES.md`} target="_blank" rel="noreferrer">Engineering notes</a>
          <a href={`${REPO_URL}/tree/main/bench`} target="_blank" rel="noreferrer">Benchmarks</a>
        </nav>
      </div>
    </footer>
  );
}
