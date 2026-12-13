import Benchmarks from "./components/Benchmarks";
import Console from "./components/Console";
import Footer from "./components/Footer";
import Hero from "./components/Hero";
import Memory from "./components/Memory";
import Nav from "./components/Nav";
import Pipeline from "./components/Pipeline";
import Proof from "./components/Proof";
import TokenBand from "./components/TokenBand";
import TargetCursor from "./components/reactbits/TargetCursor/TargetCursor";
import { SmoothScroll } from "./lib/motion";

export default function App() {
  return (
    <SmoothScroll>
      <TargetCursor
        cursorColor="#eceaf7"
        spinDuration={7}
        size={30}
        cornerSize={9}
        thickness={2}
        padding={7}
        dotSize={4}
        showLabel={false}
      />
      <Nav />
      <main>
        <Hero />
        <TokenBand />
        <Proof />
        <Pipeline />
        <Memory />
        <Benchmarks />
        <Console />
      </main>
      <Footer />
    </SmoothScroll>
  );
}
