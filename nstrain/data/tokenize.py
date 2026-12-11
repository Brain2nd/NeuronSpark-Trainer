"""One downloaded file -> a uint32 token stream (documents in a seeded random order, each written in the line's frame,
``[bos] document eos``: nstrain.data.frame); the file is then deleted.

The documents of a corpus file are often grouped (by site, forum thread, crawl segment, language ...); the stream holds
them in a random order fixed by ``doc_seed``, so any stretch of it -- a training window, the part of the file a cycle
takes (nstrain.data.work), a validation row -- is a uniform sample of the file's documents.

A document is encoded as the tokenizer's own files encode a text, as MiniCPM encodes its own corpora (TEXT): the
string of a token of the tokenizer's added vocabulary written in a document encodes as that token -- the
"<|im_start|>" / "<|im_end|>" of a chat, the "<|fim_prefix|>" ... of fill-in-the-middle code, and as well "<param" of
a C# comment, "<function" of "#include <functional>", "/think" of a path, "<s>" / "</s>" of HTML or of a Python
string (openbmb/InfLLM-V2-data-5B, MiniCPM's pretokenized corpus, holds the token ids of every such string; 44 of its
7.19 million documents write "</s>" in their text).  A document whose text writes a token of the frame holds that
token inside it, besides the frame's own tokens written around it; the stream counts them (``frame_in_text``) and is
checked against the count.  A source's literal row markers (``markers``, e.g. "<s>" / "</s>" around each row) are
removed first: they are the corpus's framing written as text; the stream's frame is written as tokens.  What is cut
off with them (UNMARK): the whitespace outside the markers and the one space a row writes after its start marker (the
corpus's rows are MiniCPM's token ids decoded, and that space is the SentencePiece dummy prefix of a document's first
piece, not a character of the document); every other character is the document's, the whitespace at its end too (the
row's token ids hold it).  A document cut out so is the text MiniCPM's own tokenizer decodes from the row's token ids
between its start and end tokens.

Held-out documents: a document whose text hashes below ``holdout["share"]`` (blake2b of ``holdout["salt"]`` and the
text -- of a marked source's document, the text without the whitespace at its two ends --; the same in every file,
revision, epoch and line) is validation data.  A training stream (``keep`` "train")
leaves it out; a validation stream (``keep`` "val") holds only such documents -- of the whole file, shuffled, then
the first ones up to ``max_tokens``.

Output per input file: ``<out>.bin`` (uint32 tokens) and ``<out>.json`` (provenance: repo / path / revision / epoch /
doc_seed, text mode, frame, unmarking rule; tokens, documents, text bytes, added tokens in the encoded texts, the
frame's tokens in the written documents' texts, blake2b of the .bin, seconds), both fsynced before the file's download
is deleted: a crash of the host leaves a stream whole or absent.  The tokenizer is a ``tokenizer.json`` (Hugging Face
``tokenizers``, batch encoding on RAYON threads; deterministic for a given tokenizer file and library version).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

TEXT = "added-tokens-as-tokens"  # how documents are encoded (in every stream's meta and validation index; see above)
UNMARK = "markers-and-dummy-prefix"  # what is cut off a marked source's rows (_unmark): "unmark" in the meta of its
                                     # streams and in its held-out index (null for a source without markers); a stream
                                     # or index of another rule is made again (none recorded: before 2026-12-11 the
                                     # whitespace at both ends of the document was cut off too)
_TOK = {}


def _tokenizer(path: str):
    """The tokenizer as its own files define it: every added token's string in a text matched, as the ``tokenizers``
    library encodes by default."""
    if path not in _TOK:
        from tokenizers import Tokenizer
        t = Tokenizer.from_file(path)
        t.encode_special_tokens = False
        _TOK[path] = t
    return _TOK[path]


def _fsync(path, directory: bool = False) -> None:
    fd = os.open(path, os.O_RDONLY | (os.O_DIRECTORY if directory else 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _texts(path: Path, fields: Sequence[str], batch_rows: int) -> Iterator[List[str]]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(str(path))
        for rb in pf.iter_batches(columns=list(fields), batch_size=batch_rows):
            cols = [rb.column(f).to_pylist() for f in fields]
            if len(cols) == 1:
                yield [x or "" for x in cols[0]]
            else:
                yield ["\n\n".join(x for x in row if x) for row in zip(*cols)]
    else:                                                            # jsonl
        buf: List[str] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                buf.append("\n\n".join(str(r[k]) for k in fields if r.get(k)))
                if len(buf) == batch_rows:
                    yield buf
                    buf = []
        if buf:
            yield buf


def seed_words(text: str) -> list:
    """A seed for numpy's generators from a string (four 32-bit words of its blake2b)."""
    d = hashlib.blake2b(text.encode(), digest_size=16).digest()
    return [int.from_bytes(d[i:i + 4], "little") for i in range(0, 16, 4)]


def unmark_rule(markers: Sequence[str]) -> Optional[str]:
    """The rule a source's rows are cut by (recorded as "unmark"): UNMARK for a source with markers, else None."""
    return UNMARK if any(markers) else None


def _unmark(t: str, markers: Sequence[str]) -> Tuple[str, str]:
    """A marked row -> (its document, the document's held-out key): see UNMARK in the module documentation.  The key
    is the document without the whitespace at its two ends (the held-out split of the source as drawn before
    UNMARK)."""
    begin, end = markers
    doc = t
    if begin and doc.lstrip().startswith(begin):
        doc = doc.lstrip()[len(begin):]
        if doc.startswith(" "):                                      # the dummy prefix of its first piece
            doc = doc[1:]
    if end and doc.rstrip().endswith(end):
        doc = doc.rstrip()[:-len(end)]
    return doc, doc.strip()


def held(text: str, holdout: dict) -> bool:
    """A held-out (validation) document: its text's blake2b with the salt below ``share`` of the hash range."""
    h = hashlib.blake2b(holdout["salt"].encode() + text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "big") < holdout["share"] * 2.0 ** 64


def tokenize_file(path: str, fields: Sequence[str], tokenizer_json: str, frame: dict, out_prefix: str,
                  provenance: dict, doc_seed: str, holdout: dict, keep: str = "train",
                  markers: Sequence[str] = ("", ""), max_tokens: int = 0, batch_rows: int = 4096,
                  delete: bool = True) -> dict:
    import numpy as np                                               # (not at import: work.py imports TEXT)
    from nstrain.data import frame as F
    if keep not in ("train", "val"):
        raise ValueError(f"keep must be 'train' or 'val', got {keep!r}")
    t0 = time.time()
    before, after = F.around(frame)                                  # the ids around every document
    tok = _tokenizer(tokenizer_json)
    added = np.asarray(sorted(tok.get_added_tokens_decoder()), dtype=np.uint32)
    around = sorted(set(before + after))                             # the frame's tokens
    head, tail = np.asarray(before, dtype=np.uint32), np.asarray(after, dtype=np.uint32)
    n_added = 0                                                      # added tokens in the encoded texts
    src = Path(path)
    out_bin = Path(out_prefix + ".bin")
    raw = out_bin.with_suffix(f".bin.raw{os.getpid()}")       # file order; a leftover writer never interleaves
    tmp = out_bin.with_suffix(f".bin.part{os.getpid()}")
    try:                                                             # a failed file leaves no temporaries
        lens: List[int] = []
        framed: Dict[int, List[int]] = {}                            # a document whose text writes tokens of the
                                                                     # frame: how many of each (``around``)
        n_bytes = n_other = 0
        with open(raw, "wb") as f:
            for texts in _texts(src, fields, batch_rows):
                docs = [_unmark(t, markers) for t in texts] if any(markers) else [(t, t) for t in texts]
                docs = [(d, k) for d, k in docs if k]                # (document, held-out key); empty ones dropped
                texts = [d for d, k in docs if held(k, holdout) == (keep == "val")]
                n_other += len(docs) - len(texts)
                if not texts:
                    continue
                parts = []
                for e in tok.encode_batch(texts, add_special_tokens=False):
                    ids = np.asarray(e.ids, dtype=np.uint32)
                    n_added += int(np.isin(ids, added).sum())
                    c = [int((ids == i).sum()) for i in around]
                    if any(c):
                        framed[len(lens)] = c
                    parts += [head, ids, tail]
                    lens.append(len(before) + len(e.ids) + len(after))
                f.write(np.concatenate(parts).tobytes())
                n_bytes += sum(len(t.encode("utf-8")) for t in texts)
        size = np.asarray(lens, dtype=np.int64)
        first = np.concatenate(([0], np.cumsum(size)[:-1])) if lens else size
        order = np.random.default_rng(seed_words(doc_seed)).permutation(len(lens))
        all_tokens = int(size.sum())
        if max_tokens:                                                   # the first shuffled documents up to it
            order = order[:int(np.searchsorted(np.cumsum(size[order]), max_tokens, side="right")) + 1]
        n_doc, n_tok = int(order.size), int(size[order].sum())
        kept = np.zeros(len(lens), dtype=bool)
        kept[order] = True
        in_text = {int(i): sum(c[j] for d, c in framed.items() if kept[d]) for j, i in enumerate(around)}
        digest = hashlib.blake2b(digest_size=16)
        written = {int(i): 0 for i in around}                        # the frame's tokens in the stream as written
        with open(tmp, "wb") as f:
            if n_tok:
                mm = np.memmap(raw, dtype=np.uint32, mode="r")
                for chunk in np.array_split(order, max(1, n_doc // 4096)):
                    a = np.concatenate([mm[first[d]:first[d] + size[d]] for d in chunk])
                    for i in written:
                        written[i] += int((a == i).sum())
                    b = a.tobytes()
                    f.write(b)
                    digest.update(b)
                del mm
            f.flush()
            os.fsync(f.fileno())
        # every document once in its frame, and the frame's tokens the written documents' texts write: no more
        want = {i: n_doc * (before + after).count(i) + n for i, n in in_text.items()}
        if written != want:
            raise RuntimeError(f"{src}: the stream of {n_doc} documents holds the frame's tokens {written} times, "
                               f"{want} expected (frame {F.describe(frame)}, the documents' texts write {in_text})")
        os.replace(tmp, out_bin)
        os.unlink(raw)
    except BaseException:
        for x in (raw, tmp):
            if x.exists():
                x.unlink()
        raise
    meta = dict(provenance, doc_seed=doc_seed, keep=keep, holdout=holdout, text=TEXT, frame=frame,
                unmark=unmark_rule(markers),
                file_bytes=src.stat().st_size, tokens=n_tok, tokens_before_cap=all_tokens, docs=n_doc,
                other_docs=n_other, text_bytes=n_bytes, added_in_text=n_added,
                frame_in_text={str(i): n for i, n in in_text.items()}, blake2b=digest.hexdigest(),
                seconds=round(time.time() - t0, 2))
    j = Path(out_prefix + ".json")
    jt = j.with_name(f"{j.name}.tmp{os.getpid()}")
    with open(jt, "w") as f:
        f.write(json.dumps(meta))
        f.flush()
        os.fsync(f.fileno())
    os.replace(jt, j)
    _fsync(j.parent, directory=True)                                 # the stream and its meta, durably
    if delete:
        src.unlink()
    return meta


if __name__ == "__main__":
    # one job per process (``Work._fetch`` runs these as subprocesses): argv[1] = JSON of tokenize_file's arguments;
    # the last stdout line is the meta
    import signal
    from nstrain.proc import PREPARER, die_with_parent
    die_with_parent(PREPARER, signal.SIGKILL)       # a killed preparer leaves no writer behind
    job = json.loads(sys.argv[1])
    print(json.dumps(tokenize_file(**job)), flush=True)
