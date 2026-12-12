import Benchmarks from "./components/Benchmarks";
import Console from "./components/Console";
import Footer from "./components/Footer";
import Hero from "./components/Hero";
import Memory from "./components/Memory";
import Nav from "./components/Nav";
import Pipeline from "./components/Pipeline";
import { SmoothScroll } from "./lib/motion";

export default function App() {
  return (
    <SmoothScroll>
      <Nav />
      <main>
        <Hero />
        <Pipeline />
        <Memory />
        <Benchmarks />
        <Console />
      </main>
      <Footer />
    </SmoothScroll>
  );
}
