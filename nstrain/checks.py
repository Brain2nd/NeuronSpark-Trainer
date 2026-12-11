"""Checks before a line trains (the trainer at every start, ``nstrain check`` without a GPU).

:func:`start_problems`: the checkpoint the line continues from (or a branch's fork point) and run.json belong together,
and no line continues this one (``CONTINUED.json`` in its run directory, written by a branch with ``continue_parent``
when it takes over the line's SwanLab run and backup repository: nstrain.trainer).
:func:`preflight`: the data line and the held-out streams can serve this configuration, and the code computes the
metric set the line records (``metrics``), so a problem shows at the start instead of hours later (at the first
validation, the first cycle of a new recipe, ...).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

from nstrain import config as C
from nstrain import schedule as sched

CONTINUED = "CONTINUED.json"         # in a line's run directory: the line that continues it (nstrain.trainer)


def start_problems(cfg: C.RunConfig, meta: dict, data_state: dict, forking: bool) -> List[str]:
    """Why the checkpoint ``meta`` (the line's newest, or ``fork_from`` at a branch's first start) and this
    configuration do not belong together ([] if they do)."""
    from nstrain.data import frame as F
    from nstrain.data.stream import ORDER_FORMAT
    old, allowed, problems = meta["run"], set(cfg.allow_changes), []
    cont = cfg.run_dir / CONTINUED
    if cont.exists():                                                # (written by the line that continues it)
        c = json.loads(cont.read_text())
        problems.append(f"the line {c.get('line')!r} ({c.get('run_dir')}) continues this line after its update "
                        f"{c.get('update')}, in its SwanLab run {c.get('run_id')} and its backup repository "
                        f"({cont}): this line does not train again")
    if meta["data"].get("order", 1) != ORDER_FORMAT:
        problems.append(f"the checkpoint's data position is in sample order {meta['data'].get('order', 1)}, this "
                        f"nstrain reads order {ORDER_FORMAT}: resuming would repeat and skip data")
    if meta["code"]["tokenizer_sha256"] != data_state["tokenizer_sha256"]:
        problems.append("the checkpoint was trained with another tokenizer")
    # (no allow_changes for the frame: a checkpoint of another frame is first brought to the data's, weights included)
    if not F.same(meta.get("frame"), data_state.get("frame")):
        problems.append(f"the checkpoint was trained on rows whose documents stand in the frame "
                        f"{F.describe(meta.get('frame'))}, the data line {cfg.data_work} writes "
                        f"{F.describe(data_state.get('frame'))}: the model has not met these rows' start and end "
                        "tokens where they stand now, and the line continues only from a checkpoint of the data's "
                        "frame")
    if meta["model_config"] != cfg.model and "model" not in allowed:
        problems.append(f"model configuration differs from the checkpoint's: {meta['model_config']} -> {cfg.model}")
    if not sched.same_until(cfg.schedule, old["schedule"], float(meta["tokens"])) and "schedule" not in allowed:
        problems.append(f"the schedule differs from the checkpoint's before token {meta['tokens']}")
    new = cfg.to_dict()
    if forking:
        d = meta["data"]
        if not meta.get("keep") or int(d["sample"]) != 0:
            problems.append(f"fork_from must be a kept cycle-end checkpoint (keep {meta.get('keep')}, "
                            f"sample {d['sample']})")
        par = data_state.get("parent") or {}
        if Path(par.get("root", "")) != Path(d["work"]) or int(par.get("cycle", -2)) + 1 != int(d["cycle"]):
            problems.append(f"the branch data {cfg.data_work} was forked from {par.get('root')} cycle "
                            f"{par.get('cycle')}, the checkpoint ends cycle {int(d['cycle']) - 1} of {d['work']}")
        if Path(meta["run_dir"]) == cfg.run_dir:
            problems.append("a branch needs its own run directory")
        end, total = sched.end_of(cfg.schedule), data_state.get("total_tokens")
        if end is not None and total is not None and end < float(meta["tokens"]) + float(total):
            problems.append(f"the schedule ends at {end:.0f} tokens, before the branch's data "
                            f"({float(meta['tokens']) + float(total):.0f})")
        problems += C.frozen_differences(new, old, allowed, [k for k in C.FROZEN if k not in C.FORK_FREE],
                                         tokens=float(meta["tokens"]))
    else:
        problems += C.frozen_differences(new, old, allowed, tokens=float(meta["tokens"]))
        if Path(meta["run_dir"]) != cfg.run_dir and "run_dir" not in allowed:
            problems.append(f"the checkpoint belongs to {meta['run_dir']} (allow_changes \"run_dir\" adopts it)")
    return problems


def preflight(cfg: C.RunConfig) -> List[str]:
    """The data line loads (tokenizer file and library as at init), every recipe source is calibrated and pinned,
    every sequence length of the line has engine settings and held-out rows (of the line's revisions, holdout rule,
    text encoding and frame; every held-out directory in the line's frame, as the trainer reads them), the SwanLab
    key file and the backup's token file (when set) hold a key, huggingface_hub has what the backup uses (when
    set)."""
    from nstrain.data import frame as F
    from nstrain.data.batches import val_rows
    from nstrain.data.sources import SOURCES, unmark_of
    from nstrain.data.tokenize import TEXT
    from nstrain.data.work import Work
    from nstrain.probes import METRICS_VERSION
    problems = []
    if cfg.metrics is not None and cfg.metrics != METRICS_VERSION:
        problems.append(f"the line records the metric set {cfg.metrics!r}, this nstrain computes {METRICS_VERSION!r}: "
                        f"to adopt it, set metrics to {METRICS_VERSION!r} and list \"metrics\" in allow_changes")
    if cfg.tracker.key_file is not None:
        try:
            if not Path(cfg.tracker.key_file).read_text().strip():
                problems.append(f"tracker.key_file {cfg.tracker.key_file} is empty")
        except OSError as e:
            problems.append(f"tracker.key_file {cfg.tracker.key_file} cannot be read: {e}")
    if cfg.backup is not None and cfg.backup.token_file is not None:
        try:
            if not Path(cfg.backup.token_file).read_text().strip():
                problems.append(f"backup.token_file {cfg.backup.token_file} is empty")
        except OSError as e:
            problems.append(f"backup.token_file {cfg.backup.token_file} cannot be read: {e} (the line's Hugging "
                            "Face key: nstrain run RUN --hf-key KEY)")
    if cfg.backup is not None:
        import huggingface_hub
        lack = [m for m in ("super_squash_history", "list_lfs_files", "permanently_delete_lfs_files")
                if not hasattr(huggingface_hub.HfApi, m)]
        if lack:
            problems.append(f"backup: huggingface_hub {huggingface_hub.__version__} has no {', '.join(lack)} "
                            "(nstrain.backup needs a newer one)")
    try:
        st = Work(cfg.data_work).load()
    except (OSError, RuntimeError, KeyError, ValueError) as e:
        return problems + [f"data line {cfg.data_work}: {e}"]
    problems += C.check_lengths(cfg, st)
    r = cfg.guards.share_reserve_gb
    if r is not None:                                                # the line trains beside other processes
        for L, x in sorted(cfg.lengths.items()):
            if x.shared is None or x.shared.reserve_gb != r:
                problems.append(f"lengths.{L} has no shape beside other processes measured for the reserve of "
                                f"{r:g} GB (`nstrain tune --shared`)")
    for e in st["schedule"]:
        for s in e["weights"]:
            if s not in st["bytes_per_token"]:
                problems.append(f"source {s} of recipe {e['recipe']} is not calibrated in {cfg.data_work}")
            if s not in SOURCES or SOURCES[s].repo not in st["revisions"]:
                problems.append(f"source {s} of recipe {e['recipe']} has no pinned revision in {cfg.data_work}")
    val = Path(cfg.val_work) / "val"
    def held(s: str) -> bool:
        try:
            idx = json.loads((val / s / "index.json").read_text())
            return all((val / s / f["bin"]).exists() for t in idx["strata"] for f in t["files"])
        except (OSError, ValueError, KeyError):
            return False
    missing = sorted({s for e in st["schedule"] for s in e["weights"] if not held(s)})
    if missing:
        problems.append(f"no held-out streams of {missing} in {val} (`nstrain data val --work {cfg.val_work}`)")
    named = len(problems)                                            # the recipe's held-out rows' problems from here
    for s in sorted({s for e in st["schedule"] for s in e["weights"]} - set(missing)):
        idx = json.loads((val / s / "index.json").read_text())
        if s in SOURCES and idx.get("revision") != st["revisions"].get(SOURCES[s].repo):
            problems.append(f"held-out rows of {s} are of revision {idx.get('revision')}, the data line trains on "
                            f"{st['revisions'].get(SOURCES[s].repo)}")
        if s in SOURCES and idx.get("holdout") != Work.holdout(s):
            problems.append(f"held-out rows of {s} were chosen by {idx.get('holdout')}, the data line leaves out "
                            f"{Work.holdout(s)}: they may be trained on")
        if idx.get("text") != TEXT:
            problems.append(f"held-out rows of {s} were encoded with text mode {idx.get('text')!r}, the data line "
                            f"with {TEXT!r}: rebuild them (`nstrain data val --work {cfg.val_work}` remakes an index "
                            "of another text mode)")
        if not F.same(idx.get("frame"), st["frame"]):
            problems.append(f"held-out rows of {s} hold their documents in the frame {F.describe(idx.get('frame'))}, "
                            f"the data line writes {F.describe(st['frame'])}: rebuild them (`nstrain data val --work "
                            f"{cfg.val_work}` remakes an index of another frame)")
        if idx.get("unmark") != unmark_of(s):
            problems.append(f"held-out documents of {s} were cut out of their rows by the rule {idx.get('unmark')!r}, "
                            f"the data line cuts by {unmark_of(s)!r}: rebuild them (`nstrain data val --work "
                            f"{cfg.val_work}` remakes an index of another rule)")
    # Every held-out directory read as the trainer reads it, in the line's frame, once the recipe's rows are right (a
    # problem named above is not named again); a directory's problem is named once over the lengths.
    seen = set()
    for L in sorted({int(e["seq_len"]) for e in st["schedule"]} & set(cfg.lengths)
                    if not missing and len(problems) == named else ()):
        try:
            if not val_rows(cfg.val_work, L, cfg.validation.rows, cfg.length(L, False).micro_rows, frame=st["frame"]):
                problems.append(f"no held-out streams of {L + 1} tokens in {val}")
        except (FileNotFoundError, RuntimeError) as e:
            if str(e) not in seen:
                seen.add(str(e))
                problems.append(f"held-out rows of {L}: {e}")
    return problems
