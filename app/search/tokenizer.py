"""Korean tokenization for lexical search."""

from kiwipiepy import Kiwi


class KoreanTokenizer:
    def __init__(self):
        self.kiwi = Kiwi()

    def tokenize(self, text: str) -> list[str]:
        return [token.form.lower() for token in self.kiwi.tokenize(text)]
