"""Word error rates of the token ids `native-decoder-spike --dump` wrote, on the
`dictation` set (LibriSpeech-20), scored as `transcribe-eval` scores packages.

    .venv/bin/python spikes/native-decoder/wer.py models/parakeet-tdt-0.6b-v3 tokens.json
"""

import json
import sys
from pathlib import Path

from transcribe_models.decode.parakeet import Vocab
from transcribe_models.eval import datasets, wer


def main() -> None:
    package, dump = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
    vocab = Vocab(package / "vocab.sentencepiece")
    normalize = wer.normalizer("en")
    utterances = datasets.dictation()
    print("| decoder | WER | errors / words |\n|---|---|---|")
    for name in ("float32", "coreml", "int8"):
        total = wer.total(
            [wer.errors(normalize(u.text), normalize(vocab.decode(dump[u.id][name])), "en") for u in utterances]
        )
        print(f"| {name} | {100 * total.wer:.2f} % | {total.errors} / {total.words} |")


if __name__ == "__main__":
    main()
