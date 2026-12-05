"""``nstrain tracker-import RUN``: a line's W&B run moved to SwanLab under the same run id (W&B is not reachable from
mainland China; nothing on W&B is changed).

1. Export (read-only, on a host that reaches W&B): every history row of the run (``scan_history``, holes filled
   from the sampled history as the W&B tracker did), its config, name and state, into ``--export DIR``
   (``meta.json``, ``config.json``, ``history.jsonl``).  An export already in DIR is used as it is (written
   elsewhere: copy the directory to the line's host).
2. Import: the SwanLab run of the same id in ``tracker.project`` (created; or continued, SwanLab drops the steps it
   already holds, so an interrupted import is completed by running it again), named as on W&B, its config the W&B
   run's config plus ``imported_from``; every row logged at its step (the keys W&B adds itself, ``_runtime`` and
   ``_timestamp``, are not).
3. Check: every value read back from the server (every metric, every step) against the export; NaN must come back
   NaN, an infinity comes back NaN (SwanLab stores it so), every other value within IMPORT_RTOL.  A difference ends
   the command before anything in the run directory is changed.
4. The run directory: ``tracker_run.json`` (the run, ready; ``imported_from``), ``wandb_run.json`` renamed
   ``wandb_run.json.imported``, run.json's ``wandb`` section replaced by ``tracker`` (project kept; workspace, key
   file and visibility as given) and the FROZEN tracker keys that differ from the checkpoints' (the old section's
   ``entity``, ``key_file``) listed in ``allow_changes`` (they may be removed once the line has written a checkpoint
   with the new section).
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, Optional

IMPORT_RTOL = 1e-12             # SwanLab returns a float64 within an ulp or two of what was logged


def _num(v):
    """A loggable number (bool -> int), a NaN for W&B's "NaN"/"Infinity" strings, or None (not a scalar)."""
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        return v
    if isinstance(v, str) and v in ("NaN", "nan", "Infinity", "-Infinity", "inf", "-inf"):
        return float(v.replace("Infinity", "inf"))
    return None


def export(path: str, key_file: Optional[str], out: Path) -> None:
    """The W&B run ``path`` (entity/project/id) into ``out`` (read-only)."""
    if key_file is not None:
        os.environ["WANDB_API_KEY"] = Path(key_file).read_text().strip()
    os.environ["WANDB_SILENT"] = "true"
    import wandb
    out.mkdir(parents=True, exist_ok=True)
    r = wandb.Api(timeout=120).run(path)
    last = int(r.lastHistoryStep)
    got: Dict[int, dict] = {}
    for row in r.scan_history(page_size=1000):
        s = row.get("_step")
        if s is not None:
            got.setdefault(int(s), {k: v for k, v in row.items() if v is not None})
    if any(s not in got for s in range(1, last + 1)):
        for row in r.history(samples=last + 1, pandas=False):
            s = row.get("_step")
            if s is not None and int(s) not in got:
                got[int(s)] = {k: v for k, v in row.items() if v is not None}
    missing = [s for s in range(1, last + 1) if s not in got]
    if missing:
        raise RuntimeError(f"{path}: {len(missing)} steps of 1..{last} not readable from W&B (first {missing[0]})")
    with open(out / "history.jsonl.tmp", "w") as f:
        for s in sorted(got):
            f.write(json.dumps(got[s], allow_nan=True) + "\n")
    (out / "config.json").write_text(json.dumps(dict(r.config), indent=1, default=str))
    (out / "meta.json").write_text(json.dumps({"path": path, "name": r.name, "state": r.state,
                                               "created_at": r.created_at, "last_step": last}, indent=1))
    os.replace(out / "history.jsonl.tmp", out / "history.jsonl")


def _rows(export_dir: Path):
    with open(export_dir / "history.jsonl") as f:
        for line in f:
            r = json.loads(line)
            step = int(r["_step"])
            yield step, {k: _num(v) for k, v in r.items() if not k.startswith("_") and _num(v) is not None}


def upload(export_dir: Path, workspace: Optional[str], project: str, key_file: Optional[str], public: bool) -> str:
    """The export logged into the SwanLab run of the same id; the run's path."""
    from nstrain.tracker import Tracker
    meta = json.loads((export_dir / "meta.json").read_text())
    config = json.loads((export_dir / "config.json").read_text())
    run_id = meta["path"].rsplit("/", 1)[1]
    tr = Tracker(project, meta["name"], dict(config, imported_from=f"wandb:{meta['path']}"), workspace,
                 key_file=key_file, public=public)
    tr.create(run_id)
    t0, n = time.time(), 0
    for step, row in _rows(export_dir):
        tr.log(step, row)
        n += 1
        if n % 10000 == 0:
            print(f"logged {n} rows ({time.time() - t0:.0f} s)", flush=True)
    tr.finish()
    print(f"logged {n} rows, delivered ({time.time() - t0:.0f} s)", flush=True)
    return tr._path(run_id)


def check(export_dir: Path, path: str, workspace: Optional[str], project: str, key_file: Optional[str]) -> dict:
    """Every exported value against the server's; raises on the first kind of difference found (with counts)."""
    from nstrain.tracker import Tracker
    tr = Tracker(project, "", {}, workspace, key_file=key_file)
    want: Dict[int, dict] = dict(_rows(export_dir))
    keys = sorted({k for r in want.values() for k in r})
    exp = tr._api().run(path)
    have = tr._read(exp, keys, None, None)
    stats = {"steps": len(want), "values": 0, "exact": 0, "nan": 0, "inf_as_nan": 0, "close": 0}
    bad = []
    for s, row in want.items():
        got = have.get(s, {})
        for k, a in row.items():
            stats["values"] += 1
            b = got.get(k)
            if b is None:
                bad.append((s, k, a, "missing"))
                continue
            a, b = float(a), float(b)
            if math.isnan(a) or math.isinf(a):
                if math.isnan(b):
                    stats["nan" if math.isnan(a) else "inf_as_nan"] += 1
                else:
                    bad.append((s, k, a, b))
            elif a == b:
                stats["exact"] += 1
            elif math.isclose(a, b, rel_tol=IMPORT_RTOL, abs_tol=0.0):
                stats["close"] += 1
            else:
                bad.append((s, k, a, b))
    extra = sum(1 for s, r in have.items() for k in r if s not in want or k not in want[s])
    stats["extra_on_server"] = extra
    if bad or extra:
        raise RuntimeError(f"{path}: {len(bad)} values differ or are missing (first {bad[:5]}), {extra} values on "
                           f"the server that the export does not have; {stats}")
    return stats


def adopt(run_dir: Path, source: str, path: str, workspace: Optional[str], key_file: Optional[str],
          public: bool) -> None:
    """The run directory switched to the SwanLab run ``path`` imported from the W&B run ``source`` (step 4 of the
    module docstring; run.json keeps its other entries as they are)."""
    from nstrain import config as C
    from nstrain.data.work import _write_atomic
    from nstrain.tracker import RunRecord
    rf = run_dir / C.RUN_FILE
    d = json.loads(rf.read_text())
    old = run_dir / "wandb_run.json"
    rec = json.loads(old.read_text()) if old.exists() else None
    run_id = path.rsplit("/", 1)[1]
    if rec is not None and rec["run_id"] != run_id:
        raise RuntimeError(f"{old} names run {rec['run_id']}, the import is of {run_id}")
    if "wandb" in d:
        w = d.pop("wandb")
        d["tracker"] = {"project": w["project"], "workspace": workspace, "retry_s": w.get("retry_s", 7200.0),
                        "key_file": key_file, "public": public}
        latest = run_dir / "checkpoints" / "latest"                  # (nstrain.ckpt: one line, the directory name)
        if latest.exists():
            ck = json.loads((latest.parent / latest.read_text().strip() / "trainer.json").read_text())["run"]
            diff = [k for k in ("tracker.project", "tracker.workspace", "tracker.key_file")
                    if C.frozen_view(d)[k] != C.frozen_view(ck)[k]]
            d["allow_changes"] = sorted(set(d.get("allow_changes", [])) | set(diff))
        C.from_dict(d, where=str(rf))                                # valid before anything is written
    base = rec or {"run_id": run_id, "kind": "start", "source": None, "source_step": None}
    RunRecord(run_dir / "tracker_run.json").save(dict(base, ready=True, imported_from=f"wandb:{source}"))
    _write_atomic(rf, json.dumps(d, indent=1) + "\n")
    if old.exists():
        os.replace(old, old.with_name(old.name + ".imported"))


def main(run, export_dir: Optional[str], workspace: Optional[str], key_file: Optional[str], public: bool) -> int:
    """Steps 1-4 for the line ``run``."""
    from nstrain import config as C
    run_dir = C.run_file(run).parent
    d = json.loads((run_dir / C.RUN_FILE).read_text())
    if "wandb" not in d:
        print(f"{run_dir}: run.json has no \"wandb\" section; nothing to import")
        return 0
    w = d["wandb"]
    old = run_dir / "wandb_run.json"
    if not old.exists():
        raise RuntimeError(f"{old}: the line has no W&B run")
    source = f"{w.get('entity') or '<default entity>'}/{w['project']}/{json.loads(old.read_text())['run_id']}"
    out = Path(export_dir) if export_dir else run_dir / "tracker_import"
    if not (out / "history.jsonl").exists():
        if source.startswith("<"):
            raise RuntimeError("run.json's wandb.entity is null: give an export (--export) written elsewhere")
        print(f"export {source} -> {out}", flush=True)
        export(source, w.get("key_file"), out)
    src = json.loads((out / "meta.json").read_text())["path"]
    if src.rsplit("/", 1)[1] != source.rsplit("/", 1)[1]:
        raise RuntimeError(f"the export in {out} is of {src}, the line's W&B run is {source}")
    key_file = str(Path(key_file).resolve()) if key_file else None
    path = upload(out, workspace, w["project"], key_file, public)
    stats = check(out, path, workspace, w["project"], key_file)
    print(f"{path}: every value checked against the export: {stats}", flush=True)
    adopt(run_dir, src, path, workspace, key_file, public)
    print(f"{run_dir}: tracker_run.json written, run.json's tracker section set, wandb_run.json renamed "
          "wandb_run.json.imported", flush=True)
    return 0
