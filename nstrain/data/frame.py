"""The frame of a document: the tokens that stand around every document of a line's token streams.

A stream of a data line (nstrain.data.tokenize) is its documents one after another, each written as

    [bos] document eos

``eos`` ends every document; ``bos`` starts every document when the line's tokenizer has a start token.  A document's
text may write the frame's tokens themselves ("</s>" in HTML or in a Python string): they encode as those tokens, as
in MiniCPM's own corpora (nstrain.data.tokenize), and the cuts of a stream take a document's end for its end token
followed by the next document's start token (a text that writes the two together is cut there as well: no token is
read twice or left out; nstrain.data.work._doc_end).  The frame is read, not chosen: :func:`derive` takes the two
tokens' names from the
tokenizer's own ``tokenizer_config.json`` (``bos_token``, ``eos_token``: what its authors call the start and the end
of a text), their ids from ``tokenizer.json``, and checks them against what ``tokenizer.json``'s template puts around
a text and against the tokenizer's chat templates (``tokenizer_config.json``'s ``chat_template``, or the files
transformers keeps them in beside it: ``chat_template.jinja``, ``chat_template.json``,
``additional_chat_templates/``).  Where those files leave the frame open or contradict each other it is an error,
unless the operator declares the frame after reading how the tokenizer's authors write their own texts (their corpora,
training scripts and templates); nothing is assumed.  ``add_bos_token`` / ``add_eos_token`` of the configuration say
whether a library call adds the tokens by itself, not whether texts carry them (a tokenizer whose authors write the
start token into their templates and corpora themselves sets ``add_bos_token`` false): they are recorded and decide
nothing.

The frame belongs to a data line's state (``state.json``: ``frame``, and ``frame_source``, what it was read from) and
to everything made from it: every stream's meta, every open file, every cycle manifest, every held-out index, and
every checkpoint of a line trained on it.  Readers compare (:func:`same`) and refuse data of another frame: rows of
another frame are another input distribution for the model, not another encoding of the same one.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import List, Optional, Tuple

PROBE = "The frame of a text."     # ordinary text: what the template puts around its tokens is the template's own


def check(frame) -> dict:
    """``frame`` if it is one -- {"bos_id": an id or None, "eos_id": an id}, two different tokens -- else ValueError."""
    if not isinstance(frame, dict) or set(frame) != {"bos_id", "eos_id"}:
        raise ValueError(f"a frame is {{'bos_id': an id or None, 'eos_id': an id}}, got {frame!r}")
    for key in ("bos_id", "eos_id"):
        v = frame[key]
        if v is None and key == "bos_id":
            continue
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f"a frame's {key} is a token id, got {v!r}")
    if frame["bos_id"] == frame["eos_id"]:
        raise ValueError(f"a frame's start and end tokens are two different tokens, got {frame!r}")
    return frame


def same(a, b) -> bool:
    """Two frames of the same tokens.  What is no frame (None: data or a checkpoint written before frames were
    recorded) equals nothing."""
    try:
        return check(a) == check(b)
    except ValueError:
        return False


def describe(frame) -> str:
    """A frame in words, for messages."""
    try:
        check(frame)
    except ValueError:
        return f"no recorded frame ({frame!r})"
    start = "" if frame["bos_id"] is None else f"token {frame['bos_id']}, "
    return f"[{start}document, token {frame['eos_id']}]"


def around(frame: dict) -> Tuple[List[int], List[int]]:
    """(the ids written before a document, the ids written after it)."""
    check(frame)
    return ([] if frame["bos_id"] is None else [frame["bos_id"]]), [frame["eos_id"]]


def template(tokenizer_json: str) -> Tuple[List[int], List[int]]:
    """What ``tokenizer.json``'s own template puts around a text: (the ids before it, the ids after it).  Padding and
    truncation the file may set are no part of the template and are left out."""
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(str(tokenizer_json))
    t.no_padding()
    t.no_truncation()
    plain = list(t.encode(PROBE, add_special_tokens=False).ids)
    full = list(t.encode(PROBE, add_special_tokens=True).ids)
    n = len(plain)
    if n:
        for i in range(len(full) - n + 1):
            if full[i:i + n] == plain:
                return full[:i], full[i + n:]
    raise RuntimeError(f"{tokenizer_json}: the probe text encodes to {plain} without the template and to {full} with "
                       "it; what the template adds cannot be read off")


def _name(cfg: dict, key: str) -> Tuple[Optional[str], Optional[str]]:
    """(the token the configuration's ``key`` names, None), or (None, why its value names no token)."""
    v = cfg.get(key)
    if v is None or isinstance(v, str):
        return v, None
    if isinstance(v, dict) and isinstance(v.get("content"), str):   # an AddedToken written out
        return v["content"], None
    return None, f"tokenizer_config.json: {key} is {v!r}, not a token"


def chat_templates(cfg: dict, beside: Path) -> List[Tuple[str, str]]:
    """The tokenizer's chat templates, (where, the template): ``cfg``'s ``chat_template`` (one template or a list of
    named ones) and the files transformers keeps them in beside its ``tokenizer_config.json`` (``chat_template.jinja``,
    ``chat_template.json``, ``additional_chat_templates/*.jinja``)."""
    out: List[Tuple[str, str]] = []

    def add(where: str, t) -> None:
        if isinstance(t, str):
            out.append((where, t))
        elif isinstance(t, list):
            out.extend((f"{where} {x.get('name')!r}", x["template"]) for x in t
                       if isinstance(x, dict) and isinstance(x.get("template"), str))
    add("tokenizer_config.json's chat_template", cfg.get("chat_template"))
    if (beside / "chat_template.jinja").is_file():
        add("chat_template.jinja", (beside / "chat_template.jinja").read_text())
    if (beside / "chat_template.json").is_file():
        add("chat_template.json", json.loads((beside / "chat_template.json").read_text()).get("chat_template"))
    extra = beside / "additional_chat_templates"
    if extra.is_dir():
        for f in sorted(extra.glob("*.jinja")):
            add(f"additional_chat_templates/{f.name}", f.read_text())
    return out


def derive(tokenizer_json: str, declared: Optional[dict] = None) -> Tuple[dict, dict]:
    """(frame, source) for the tokenizer at ``tokenizer_json``, whose own ``tokenizer_config.json`` must stand beside
    it (unchanged, from the tokenizer's repository, with its chat template files when it has them).

    The files fix the end when ``tokenizer_config.json`` names an ``eos_token`` of the tokenizer, the template of
    ``tokenizer.json`` puts nothing after a text or that token, and no chat template of the tokenizer
    (:func:`chat_templates`) writes it (there it may end a turn, not a document).  They fix the start when the
    configuration names a ``bos_token`` other than the end token and the template puts exactly that token before a
    text (a frame with a start token), or it names none and the template puts nothing there (a frame without one).
    Anything else is left open by the files, a configuration value that names no token of the tokenizer included.

    ``declared`` ({"bos": a token or None, "eos": a token}) is the operator's statement of the frame: required when
    the files leave a part of it open (it then is the frame), checked against every part they fix (a declaration
    that differs there is an error).  ``source`` records what was read: the configuration's sha256 and its tokens'
    names (a value that names no token as it stands), the ``add_*_token`` settings, the template's ids, the chat
    templates' sha256 by where they were found, what was open, and whether the frame was declared."""
    from tokenizers import Tokenizer
    path = Path(tokenizer_json)
    cfg_path = path.with_name("tokenizer_config.json")
    if not cfg_path.exists():
        raise FileNotFoundError(f"{cfg_path}: the tokenizer's own tokenizer_config.json must stand beside "
                                f"{path.name} (from the tokenizer's repository, unchanged): the start and the end "
                                "token of a document are read from it")
    raw = cfg_path.read_bytes()
    cfg = json.loads(raw)
    tok = Tokenizer.from_file(str(path))

    def token_id(name: str, what: str) -> int:
        i = tok.token_to_id(name)
        if i is None:
            raise ValueError(f"{what} {name!r} is no token of {path}")
        return int(i)

    names, unread, named = {}, {}, {}
    for k in ("bos", "eos", "pad"):
        names[k], unread[k] = _name(cfg, k + "_token")
    for k in ("bos", "eos"):
        i = None if names[k] is None else tok.token_to_id(names[k])
        if names[k] is not None and i is None:
            unread[k] = f"{cfg_path.name}'s {k}_token {names[k]!r} is no token of {path.name}"
        named[k] = None if i is None else int(i)
    before, after = template(str(path))
    chats = chat_templates(cfg, cfg_path.parent)
    ending = [w for w, t in chats if names["eos"] is not None and (names["eos"] in t or "eos_token" in t)]
    left_open = []
    if unread["eos"]:
        left_open.append(unread["eos"])
    elif named["eos"] is None:
        left_open.append("tokenizer_config.json names no eos_token")
    elif after not in ([], [named["eos"]]):
        left_open.append(f"the template of {path.name} puts the tokens {after} after a text, eos_token is "
                         f"{names['eos']!r} (token {named['eos']})")
    elif ending:
        left_open.append(f"the chat template ({', '.join(ending)}) writes eos_token {names['eos']!r} (token "
                         f"{named['eos']}): there it may end a turn, not a document")
    eos_fixed, n_open = not left_open, len(left_open)
    if unread["bos"]:
        left_open.append(unread["bos"])
    elif not ((named["bos"] is None and before == []) or (named["bos"] is not None and before == [named["bos"]])):
        left_open.append(f"the template of {path.name} puts the tokens {before} before a text, bos_token is "
                         f"{names['bos']!r}" + ("" if named["bos"] is None else f" (token {named['bos']})"))
    elif named["bos"] is not None and named["bos"] == named["eos"]:
        left_open.append(f"bos_token and eos_token are the same token {names['bos']!r} (token {named['bos']}): a "
                         "frame starts a document with another token than the one that ends it, or with none")
    bos_fixed = len(left_open) == n_open
    found = {"bos_id": named["bos"], "eos_id": named["eos"]} if eos_fixed and bos_fixed else None
    if declared is not None:
        if not isinstance(declared, dict) or set(declared) != {"bos", "eos"} or not isinstance(declared["eos"], str):
            raise ValueError(f"a declared frame is {{'bos': a token or None, 'eos': a token}}, got {declared!r}")
        stated = {"bos_id": None if declared["bos"] is None else token_id(declared["bos"], "the declared start token"),
                  "eos_id": token_id(declared["eos"], "the declared end token")}
        against = [f"the {what} token {describe_id(named[k[:3]])} (the declaration: {describe_id(stated[k])})"
                   for what, k, fixed in (("start", "bos_id", bos_fixed), ("end", "eos_id", eos_fixed))
                   if fixed and stated[k] != named[k[:3]]]
        if against:
            raise ValueError(f"the declared frame {describe(stated)} is not the one the tokenizer's own files fix: "
                             f"they fix {' and '.join(against)} ({cfg_path}, the template of {path.name})")
        frame = stated
    elif found is None:
        raise ValueError("the tokenizer's files do not fix the frame of a document (" + "; ".join(left_open) + "): "
                         "read how the tokenizer's authors write their own texts and declare it "
                         "(`nstrain data init --frame bos=<token|none>,eos=<token>`)")
    else:
        frame = found
    source = {"tokenizer_config_sha256": hashlib.sha256(raw).hexdigest(),
              **{f"{k}_token": cfg.get(f"{k}_token") if unread[k] and names[k] is None else names[k]
                 for k in ("bos", "eos", "pad")}, "add_bos_token": cfg.get("add_bos_token"),
              "add_eos_token": cfg.get("add_eos_token"), "template_before": before, "template_after": after,
              "chat_templates": {w: hashlib.sha256(t.encode()).hexdigest() for w, t in chats},
              "left_open": left_open, "declared": found is None}
    return check(frame), source


def describe_id(i: Optional[int]) -> str:
    return "none" if i is None else f"{i}"


def parse_declared(spec: str) -> dict:
    """'bos=<token|none>,eos=<token>' -> {"bos": a token or None, "eos": a token} (the ``declared`` of ``derive``)."""
    parts = dict(p.partition("=")[::2] for p in spec.split(","))
    if set(parts) != {"bos", "eos"} or not parts["eos"] or not parts["bos"]:
        raise ValueError(f"--frame {spec!r}: bos=<token|none>,eos=<token>")
    return {"bos": None if parts["bos"] == "none" else parts["bos"], "eos": parts["eos"]}
