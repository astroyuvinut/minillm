import json
from pathlib import Path

from transformers import AutoTokenizer


class Tokenizer:
    def __init__(self, path):
        self.tok = AutoTokenizer.from_pretrained(path)
        gen_cfg = Path(path) / "generation_config.json"
        eos = json.loads(gen_cfg.read_text()).get("eos_token_id", []) if gen_cfg.exists() else []
        eos = eos if isinstance(eos, list) else [eos]
        self.eos_ids = set(eos) | {self.tok.eos_token_id}

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def encode_chat(self, messages):
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.encode(text)

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)
