from pathlib import Path
from tokenizers import Tokenizer

class CodeTokenizer:
    def __init__(self, path):
        self.tokenizer = Tokenizer.from_file(str(path))

    def encode(self, text, add_special_tokens=False):
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids, skip_special_tokens=False):
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    @property
    def vocab_size(self):
        return self.tokenizer.get_vocab_size()
