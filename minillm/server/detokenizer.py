class IncrementalDetokenizer:
    def __init__(self, tokenizer, stop=()):
        self.tokenizer = tokenizer
        self.stop = [s for s in stop if s]
        self.holdback = max((len(s) for s in self.stop), default=1) - 1
        self.tokens = []
        self.prefix_offset = 0
        self.read_offset = 0
        self.text = ""
        self.emitted = 0
        self.stopped = False

    def add(self, token):
        self.tokens.append(token)
        prefix = self.tokenizer.decode(self.tokens[self.prefix_offset:self.read_offset])
        full = self.tokenizer.decode(self.tokens[self.prefix_offset:])
        if len(full) > len(prefix) and not full.endswith("�"):
            self.text += full[len(prefix):]
            self.prefix_offset = self.read_offset
            self.read_offset = len(self.tokens)
        return self._release(final=False)

    def flush(self):
        return self._release(final=True)

    def _release(self, final):
        if self.stopped:
            return ""
        for s in self.stop:
            idx = self.text.find(s, max(0, self.emitted - len(s) + 1))
            if idx != -1:
                self.text = self.text[:idx]
                self.stopped = True
                final = True
                break
        end = len(self.text) if final else max(self.emitted, len(self.text) - self.holdback)
        delta = self.text[self.emitted:end]
        self.emitted = end
        return delta
