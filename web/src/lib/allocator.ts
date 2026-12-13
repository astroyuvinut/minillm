export const HUES = ["#57d9e3", "#9c86ff", "#ff6fa8", "#f4c35a"];
export const BLOCK_TOKENS = 16;

export type SimRequest = {
  id: number;
  hue: string;
  shade: number;
  prompt: number;
  target: number;
  tokens: number;
  blocks: number[];
  bornAt: number;
};

function rng(seed: number) {
  return () => {
    seed = (seed * 1664525 + 1013904223) % 4294967296;
    return seed / 4294967296;
  };
}

export class Allocator {
  readonly size: number;
  readonly owner: Int32Array;
  readonly freedAt: Float64Array;
  readonly freedHue: string[];
  readonly running = new Map<number, SimRequest>();
  readonly waiting: SimRequest[] = [];
  private free: number[];
  private nextId = 1;
  private rand: () => number;
  private arrivalRate: number;
  preemptions = 0;
  finished = 0;
  steps = 0;

  constructor(size: number, seed = 5) {
    this.size = size;
    this.owner = new Int32Array(size).fill(-1);
    this.freedAt = new Float64Array(size).fill(-Infinity);
    this.freedHue = new Array(size).fill("");
    this.free = Array.from({ length: size }, (_, i) => i);
    this.rand = rng(seed);
    this.arrivalRate = (0.58 * size) / (17 * 215);
  }

  get used() {
    return this.size - this.free.length;
  }

  request(id: number) {
    return this.running.get(id);
  }

  private make(prompt: number, target: number, now: number): SimRequest {
    const id = this.nextId++;
    return { id, hue: HUES[id % HUES.length], shade: 0.55 + this.rand() * 0.45, prompt, target, tokens: 0, blocks: [], bornAt: now };
  }

  private release(req: SimRequest, now: number) {
    for (const b of req.blocks) {
      this.owner[b] = -1;
      this.freedAt[b] = now;
      this.freedHue[b] = req.hue;
      this.free.push(b);
    }
    req.blocks = [];
    this.running.delete(req.id);
  }

  private claim(req: SimRequest) {
    const b = this.free.shift();
    if (b === undefined) return false;
    this.owner[b] = req.id;
    req.blocks.push(b);
    return true;
  }

  private preemptNewest(except: SimRequest, now: number) {
    let newest: SimRequest | undefined;
    for (const r of this.running.values()) if (r !== except && (!newest || r.bornAt > newest.bornAt)) newest = r;
    if (!newest) return false;
    this.release(newest, now);
    newest.tokens = 0;
    this.waiting.unshift(newest);
    this.preemptions++;
    return true;
  }

  private admit(now: number) {
    while (this.waiting.length) {
      const req = this.waiting[0];
      const need = Math.ceil((req.prompt + req.tokens + 1) / BLOCK_TOKENS);
      if (need > this.free.length) return;
      this.waiting.shift();
      req.bornAt = now;
      req.tokens = req.prompt;
      this.running.set(req.id, req);
      for (let i = 0; i < need; i++) this.claim(req);
    }
  }

  submit(prompt: number, target: number, now: number, front = false) {
    const req = this.make(prompt, target, now);
    if (front) this.waiting.unshift(req);
    else this.waiting.push(req);
    return req;
  }

  arrive(now: number) {
    let lambda = this.arrivalRate;
    while (this.rand() < lambda) {
      const prompt = 20 + Math.floor(this.rand() ** 1.6 * 300);
      const target = prompt + 30 + Math.floor(this.rand() * 370);
      this.submit(prompt, target, now);
      lambda -= 1;
    }
  }

  step(now: number) {
    this.steps++;
    this.arrive(now);
    this.admit(now);
    for (const req of [...this.running.values()]) {
      if (!this.running.has(req.id)) continue;
      req.tokens++;
      if (req.tokens >= req.target) {
        this.release(req, now);
        this.finished++;
        continue;
      }
      if (req.tokens > req.blocks.length * BLOCK_TOKENS) {
        while (!this.claim(req)) {
          if (!this.preemptNewest(req, now)) break;
        }
      }
    }
    this.admit(now);
  }

  warm(steps: number) {
    for (let i = 0; i < steps; i++) this.step(-1e9);
  }
}
