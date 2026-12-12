import threading

TTFT_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
LATENCY_BUCKETS = (0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0)


class Histogram:
    def __init__(self, buckets):
        self.buckets = buckets
        self.counts = [0] * len(buckets)
        self.total = 0
        self.sum = 0.0

    def observe(self, value):
        for i, b in enumerate(self.buckets):
            if value <= b:
                self.counts[i] += 1
        self.total += 1
        self.sum += value

    def render(self, name, help_text):
        lines = [f"# HELP {name} {help_text}", f"# TYPE {name} histogram"]
        lines += [f'{name}_bucket{{le="{b}"}} {c}' for b, c in zip(self.buckets, self.counts)]
        lines += [f'{name}_bucket{{le="+Inf"}} {self.total}', f"{name}_sum {self.sum:.6f}", f"{name}_count {self.total}"]
        return lines


class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.finished = {}
        self.rejected = 0
        self.prompt_tokens = 0
        self.generation_tokens = 0
        self.ttft = Histogram(TTFT_BUCKETS)
        self.latency = Histogram(LATENCY_BUCKETS)

    def record_finished(self, seq):
        with self.lock:
            self.finished[seq.finish_reason] = self.finished.get(seq.finish_reason, 0) + 1
            self.prompt_tokens += len(seq.prompt)
            self.generation_tokens += len(seq.output)
            if seq.ttft is not None:
                self.ttft.observe(seq.ttft)
            if seq.finished_at is not None:
                self.latency.observe(seq.finished_at - seq.arrived)

    def record_rejected(self):
        with self.lock:
            self.rejected += 1

    def snapshot(self):
        with self.lock:
            return {
                "requests_finished": sum(self.finished.values()),
                "requests_rejected": self.rejected,
                "prompt_tokens": self.prompt_tokens,
                "generation_tokens": self.generation_tokens,
                "ttft_ms_mean": 1e3 * self.ttft.sum / self.ttft.total if self.ttft.total else None,
            }

    def render(self, engine_stats, running, waiting):
        with self.lock:
            lines = ["# HELP minillm_requests_finished_total Finished requests by reason",
                     "# TYPE minillm_requests_finished_total counter"]
            lines += [f'minillm_requests_finished_total{{reason="{r}"}} {n}' for r, n in sorted(self.finished.items())]
            lines += self._gauge("minillm_requests_rejected_total", "Requests rejected because the queue was full",
                                 self.rejected, "counter")
            lines += self._gauge("minillm_prompt_tokens_total", "Prompt tokens of finished requests",
                                 self.prompt_tokens, "counter")
            lines += self._gauge("minillm_generation_tokens_total", "Generated tokens of finished requests",
                                 self.generation_tokens, "counter")
            lines += self._gauge("minillm_requests_running", "Requests in the running batch", running)
            lines += self._gauge("minillm_requests_waiting", "Requests waiting for admission", waiting)
            lines += self._gauge("minillm_kv_blocks_total", "Usable KV cache blocks", engine_stats["kv_blocks"])
            lines += self._gauge("minillm_kv_blocks_used", "KV cache blocks held by requests",
                                 engine_stats["kv_blocks_used"])
            lines += self._gauge("minillm_prefix_cache_hit_rate", "Fraction of prompt tokens served from cache",
                                 engine_stats["prefix_hit_rate"])
            lines += self._gauge("minillm_preemptions_total", "Requests preempted for KV memory",
                                 engine_stats["preemptions"], "counter")
            lines += self._gauge("minillm_engine_steps_total", "Engine steps executed", engine_stats["steps"], "counter")
            lines += self.ttft.render("minillm_time_to_first_token_seconds", "Time to first token")
            lines += self.latency.render("minillm_request_latency_seconds", "End-to-end request latency")
        return "\n".join(lines) + "\n"

    @staticmethod
    def _gauge(name, help_text, value, kind="gauge"):
        return [f"# HELP {name} {help_text}", f"# TYPE {name} {kind}", f"{name} {value}"]
