"""SwanLab logging with one continuous curve per training line, taken from the server only (no local metric log).

SwanLab Cloud (swanlab.cn) is reachable from mainland China and from outside it.

* Every line (trunk, each branch, later stages) has one SwanLab run (an "experiment"); its id is stored in every
  checkpoint.  The step is the update number, the x axis of the charts is ``tokens`` (``define_metric``).
* Resume after a crash / stop (checkpoint at update S, the run may hold updates beyond S): the same run is resumed
  (``resume="must"``).  SwanLab drops steps at or below the last step it holds, so the replayed updates S+1.. are not
  logged twice; before that, the replayed updates are compared with the server's copy (:meth:`check_replay`).  A
  replay that differs (e.g. recomputed with another micro-batch shape after a change of GPU mode) is reported and the
  line stays in its run: the server keeps its rows up to its last step and the run continues after them.  A line gets
  a new run only for a rollback or a branch.  A resume gives the run's config again: the client (0.10.6) sets the
  config given at a resume as the run's, an empty one when none is given.
* Continuation (a branch whose ``continue_parent`` is set, run.json: the line goes on where its parent stopped, in
  another form -- a change of frame, nstrain.data.frame): no new run; the branch's rows go on in the parent's run after
  the fork update (:meth:`continue_run`: the server must hold no step above it), and the run's config becomes the
  branch's with ``continues`` (the parent line, the fork update and tokens, the parent's settings).
* Rollback (continuing from an earlier checkpoint on purpose, with different results; a branch's, from its fork point
  too): a new run of the old run's name (:meth:`name_of`; a continuation's run has its parent's), backfilled from the
  old run's server history up to S (every step, checked: :meth:`history`; every metric of every row checked on the
  new run: :meth:`confirm`), with ``rollback_of`` / ``rollback_step`` in its config, and ``continues`` when the line
  is a continuation (its rows up to the fork are still the parent's).
  SwanLab cannot rename, tag or regroup an existing run (neither its SDK nor its API has a setter, and a resume
  ignores a new name), so the old run is left as it is (:meth:`supersede` says so); nothing is deleted.
* Branch: a new run, backfilled from the parent run's server history up to the fork update; ``parent_run`` /
  ``parent_step`` in its config.
* The run of a line is recorded in ``<ckpt_root>/tracker_run.json`` (:class:`RunRecord`) as soon as it is created, with
  the backfill still to do; it is marked ready once the server holds every backfilled row with every metric
  (:meth:`confirm`: the client delivers asynchronously, a process killed before that loses what it had not sent, and
  the run's later rows would then make the hole permanent).  A restart (before or after the line's first checkpoint,
  during a backfill) resumes that run and completes the backfill (SwanLab drops steps at or below the last one it
  holds), so a line never gets a second run by accident.
* Every call to the SwanLab service made by the tracker (start, history reads) is retried with backoff for up to
  ``retry_s`` seconds (an outage stalls the start of a run instead of failing it).  Logging during the run is
  asynchronous in the SwanLab client, which keeps every row it has not delivered and retries it without limit
  (measured 2026-12-05: a 20 s and a 5 min outage in the middle of a run, every row on the server afterwards);
  ``finish`` waits until the client has delivered everything, also through an outage.
* A history request for several metric keys can come back without some of them, and without an error (swanlab.cn,
  2026-12-11: three reads of one run's rows above an update returned 1,891, 1,907 and 1,923 of the 1,923 keys that
  have points there): a key that a request returns without points is asked for alone, up to READ_TRIES times
  (:meth:`Tracker._read`).
* Rows the server never received (a crash loses what the client had not sent) are sent again at the resume from the
  rows stored in the checkpoints (nstrain.trainer): the line's curve has no hole as long as the missing updates come
  after the server's last one (the server drops steps at or below it).
* The SwanLab client handles SIGINT itself (it finishes the run as aborted); the trainer's own handler (a stop with a
  checkpoint at the next update boundary) is put back after every start of a run.
* Values: NaN is stored as NaN; an infinite value is stored as NaN by SwanLab.
* The client's local files are kept in ``<local_dir>/swanlab``; those of a process whose run finished cleanly (every
  row delivered) are removed at the next start (:meth:`Tracker.clean_local`), those of a crashed process stay.
"""
from __future__ import annotations

import json
import math
import os
import random
import secrets
import shutil
import signal
import string
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

import swanlab

AXIS = "tokens"
KEYS_PER_READ = 50                                                   # metric keys per history request
READ_TRIES = 3                                                       # requests for a key alone (Tracker._read)
CONFIRM_RTOL = 1e-12                                                 # SwanLab returns a float64 within an ulp or two


class ContinuationRefused(RuntimeError):
    """The parent's run holds updates above the fork: a branch cannot continue it (:meth:`Tracker.continue_run`)."""


class RunRecord:
    """``<ckpt_root>/tracker_run.json``: the line's SwanLab run (``run_id``), how it was created (``kind``: start,
    branch, rollback; continue, a branch going on in its parent's run, with ``continues``: the parent line, the fork
    update and tokens, the parent's settings), the run and step its history is backfilled from or continued after
    (``source``, ``source_step``) and whether that is complete (``ready``).  Written atomically."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def load(self) -> Optional[dict]:
        return json.loads(self.path.read_text()) if self.path.exists() else None

    def save(self, rec: dict) -> dict:
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(rec, indent=1))
        os.replace(tmp, self.path)
        return rec


def read_key(key_file: Optional[str]) -> Optional[str]:
    """The API key in ``key_file`` (None: the host's login, ``swanlab login``); never logged."""
    if key_file is None:
        return None
    key = Path(key_file).read_text().strip()
    if not key:
        raise RuntimeError(f"tracker.key_file {key_file} is empty")
    return key


class Tracker:
    def __init__(self, project: str, name: str, config: dict, workspace: Optional[str] = None,
                 retry_s: float = 7200.0, on_wait: Optional[Callable[[], None]] = None,
                 local_dir: Optional[Path] = None, key_file: Optional[str] = None, public: bool = False):
        self.project, self.name, self.config, self.workspace = project, name, config, workspace
        self.key = read_key(key_file)
        if self.key is not None:
            os.environ["SWANLAB_API_KEY"] = self.key                 # this process's account
        self.public = bool(public)
        self.local_dir = Path(local_dir) if local_dir is not None else None
        self.retry_s = float(retry_s)
        self.on_wait = on_wait                                       # called before every retry wait (heartbeat)
        self.run = None
        self.replay: Dict[int, dict] = {}                            # server rows above the resumed checkpoint

    # ------------------------------------------------------------------ helpers
    def _retry(self, what: str, fn: Callable):
        """``fn()``, retried with backoff (10 s doubling to 5 min, jittered) for up to ``retry_s`` seconds."""
        t0, wait = time.time(), 10.0
        while True:
            try:
                return fn()
            except Exception as e:                                   # network / service errors of the client
                if time.time() - t0 + wait > self.retry_s:
                    raise
                print(f"swanlab: {what} failed ({type(e).__name__}: {str(e)[:200]}); retrying in {wait:.0f} s",
                      flush=True)
                if self.on_wait is not None:
                    self.on_wait()
                time.sleep(wait * random.uniform(0.8, 1.2))
                wait = min(2 * wait, 300.0)

    def _api(self):
        return swanlab.Api(api_key=self.key) if self.key is not None else swanlab.Api()

    def _init(self, **kw):
        def go():
            if self.key is not None:
                swanlab.login(api_key=self.key, save=False)
            if self.local_dir is not None:
                (self.local_dir / "swanlab").mkdir(parents=True, exist_ok=True)
                kw["log_dir"] = str(self.local_dir / "swanlab")
            main = threading.current_thread() is threading.main_thread()
            sigint = signal.getsignal(signal.SIGINT) if main else None
            run = swanlab.init(project=self.project, workspace=self.workspace, mode="online", public=self.public,
                               **kw)
            if main:
                signal.signal(signal.SIGINT, sigint)                 # the trainer's stop, not the client's abort
            run.define_metric("*", x_axis=AXIS)
            return run
        return self._retry("init", go)

    def alert(self, title: str, text: str) -> None:
        """SwanLab has no alert API: the message is printed (run.log has it)."""
        print(f"swanlab: alert {title}: {text}", flush=True)

    def _path(self, run_id: str) -> str:
        ws = self.workspace or self._retry("api", lambda: self._api().user().username)
        return f"{ws}/{self.project}/{run_id}"

    def _tick(self, n: int) -> None:
        if n % 1000 == 0 and self.on_wait is not None:              # long reads / backfills keep the heartbeat
            self.on_wait()

    @staticmethod
    def _range(above: Optional[int], upto: Optional[int]) -> Optional[dict]:
        q = {}
        if above is not None:
            q["start"] = above + 1
        if upto is not None:
            q["end"] = upto
        return q or None

    def _read(self, exp, keys: List[str], above: Optional[int], upto: Optional[int]) -> Dict[int, dict]:
        """``{step: {key: value}}`` of ``keys`` with ``above < step <= upto``, every point (``all=True``).  A request
        for several keys can come back without some of them, without an error: a key that a request returns without
        points is asked for alone, up to READ_TRIES times, and taken to have no point in the range only when none of
        those requests returns one."""
        got: Dict[int, dict] = {}
        n = 0

        def ask(ks: List[str]) -> set:
            nonlocal n
            have = set()
            m = exp.metrics(keys=ks, all=True, ignore_timestamp=True, range_query=self._range(above, upto))
            for ent in m.get("list", []):
                for p in ent.get("metrics", []):
                    got.setdefault(int(p["step"]), {})[ent["key"]] = p["value"]
                    have.add(ent["key"])
                    n += 1
                    self._tick(n)
            return have

        none = []
        for i in range(0, len(keys), KEYS_PER_READ):
            ks = keys[i:i + KEYS_PER_READ]
            have = ask(ks)
            none += [k for k in ks if k not in have]
        for k in none:
            for _ in range(READ_TRIES):
                if ask([k]):
                    break
        return got

    def steps(self, path: str, above: Optional[int] = None, upto: Optional[int] = None) -> set:
        """The steps the server holds for the run ``path`` (those of the x axis, logged with every row)."""
        return self._retry(f"steps of {path}", lambda: set(self._read(self._api().run(path), [AXIS], above, upto)))

    def history(self, path: str, upto: Optional[int] = None, above: Optional[int] = None,
                complete: bool = False, keys: Optional[Iterable[str]] = None) -> List[dict]:
        """The run's server rows with ``above < _step <= upto``, sorted (``keys``: only these metrics, else every
        metric the run has).  ``complete``: every step from the first one in range to the last is required; a missing
        step raises (and is retried like a service error, the server's history may still be catching up)."""
        def go():
            exp = self._api().run(path)
            want = (sorted(set(keys) | {AXIS}) if keys is not None else
                    sorted({k.key for k in exp.series(metric_type="SCALAR", metric_class="CUSTOM")}))
            got = self._read(exp, want, above, upto)
            if complete and got:
                lo, top = min(got), max(got)
                missing = [s for s in range(lo, top + 1) if s not in got or AXIS not in got[s]]
                if missing:
                    raise RuntimeError(f"{len(missing)} steps of {lo}..{top} missing from the server's history "
                                       f"(first {missing[0]}, last {missing[-1]})")
            return [dict(got[s], _step=s) for s in sorted(got)]
        return self._retry(f"history of {path}", go)

    # ------------------------------------------------------------------ runs
    @staticmethod
    def new_id() -> str:
        """A run id (8 lowercase letters and digits), chosen before the run is created."""
        return "".join(secrets.choice(string.ascii_lowercase + string.digits) for _ in range(8))

    def create(self, run_id: str, extra_config: Optional[dict] = None, name: Optional[str] = None) -> str:
        """The run ``run_id`` of this line's name (``name``: that name instead; ``extra_config`` added to its config):
        created, or continued when a crash came after its creation (the id is recorded before this call, so a run is
        never created twice)."""
        self.run = self._init(id=run_id, resume="allow", name=name or self.name,
                              config=dict(self.config, **(extra_config or {})))
        return self.run.id

    def name_of(self, run_id: str) -> str:
        """The name of the run ``run_id`` on the server."""
        return self._retry(f"name of {run_id}", lambda: self._api().run(self._path(run_id)).name)

    def resume(self, run_id: str, ckpt_step: int, extra_config: Optional[dict] = None) -> str:
        """Continue ``run_id`` with this line's config (``extra_config`` added: the entries of the run's origin, as at
        its creation); the server's rows above ``ckpt_step`` are kept for :meth:`check_replay`."""
        self.run = self._init(id=run_id, resume="must", config=dict(self.config, **(extra_config or {})))
        self.replay = {r["_step"]: r for r in self.history(self._path(run_id), above=ckpt_step, keys=REPLAY_KEYS)}
        return self.run.id

    def continue_run(self, run_id: str, fork_step: int, extra_config: Optional[dict] = None) -> str:
        """Go on in the parent's run ``run_id`` after ``fork_step``, the update of the checkpoint the branch starts
        from.  Refused (:class:`ContinuationRefused`, nothing changed on the server) when the server holds a step
        above it: the parent went on past the fork in this run, and the branch's rows up to the run's last step would
        be dropped."""
        above = self.steps(self._path(run_id), above=fork_step)
        if above:
            raise ContinuationRefused(f"SwanLab run {run_id} holds {len(above)} updates above the fork update "
                                      f"{fork_step} ({min(above)}..{max(above)}): the parent went on past the fork in "
                                      "it, so the branch cannot continue it")
        return self.resume(run_id, fork_step, extra_config)

    def steps_from(self, run_id: str, lo: int) -> set:
        """The steps the server holds for ``run_id`` from ``lo`` on."""
        return self.steps(self._path(run_id), above=lo - 1)

    def backfill(self, src_run_id: str, upto: int) -> Dict[int, dict]:
        """Log the source run's server rows up to ``upto`` into the current run (rows at or below the current run's
        last step are dropped by SwanLab, so a backfill interrupted by a restart is completed by running it again).
        Returns the rows, ``{step: row}``, for :meth:`confirm`."""
        rows: Dict[int, dict] = {}
        for row in self.history(self._path(src_run_id), upto=upto, complete=True):
            step = row.pop("_step")
            self.log(step, row)
            rows[step] = row
            self._tick(len(rows))
        return rows

    def confirm(self, run_id: str, rows: Dict[int, dict]) -> None:
        """Wait until the server holds ``rows`` (``{step: row}``: a backfill's rows, rows sent again) in ``run_id``,
        every number of every row (within CONFIRM_RTOL; NaN and an infinity come back as NaN): the client delivers
        them asynchronously, and a process killed before that loses what it had not sent -- a step on the server is no
        proof that every metric of it is.  Retried like every call."""
        rows = {int(s): r for s, r in rows.items()}
        keys = sorted({k for r in rows.values() for k, v in r.items() if _number(v)})
        if not keys:
            return
        path, lo, top = self._path(run_id), min(rows), max(rows)
        n = sum(1 for r in rows.values() for v in r.values() if _number(v))

        def go():
            got = self._read(self._api().run(path), keys, lo - 1, top)
            bad = [(s, k) for s in sorted(rows) for k, v in rows[s].items()
                   if _number(v) and not _same(v, got.get(s, {}).get(k))]
            if bad:
                raise RuntimeError(f"{len(bad)} of the {n} values of steps {lo}..{top} are not on the server as "
                                   f"logged (first: step {bad[0][0]}, {bad[0][1]}; last: step {bad[-1][0]}, "
                                   f"{bad[-1][1]})")
        self._retry(f"rows of {run_id} on the server", go)

    def supersede(self, run_id: str, at: int) -> None:
        """SwanLab cannot rename, tag or regroup an existing run: the old run stays as it is; the new run's config
        names it (``rollback_of``, ``rollback_step``)."""
        print(f"swanlab: run {run_id} is superseded at update {at} by run {self.run.id if self.run else '?'} "
              "(SwanLab cannot mark the old run; the new run's config names it)", flush=True)

    # ------------------------------------------------------------------ use
    def check_replay(self, step: int, metrics: dict, keys=("train/loss", "train/grad_norm"),
                     rtol: float = 1e-3, shared: int = None) -> bool:
        """True if ``step`` is not on the server or matches it; consumed entries are dropped.  ``shared``: the GPU mode
        of this computation (``sys/gpu_shared``); a server row of the other mode used the other micro-batch shape, so
        it is not compared (a different split of the same update)."""
        row = self.replay.pop(step, None)
        if row is None:
            return True
        if shared is not None:
            g = row.get("sys/gpu_shared")
            if g is not None and not (isinstance(g, float) and math.isnan(g)) and int(g) != shared:
                return True
        for k in keys:
            a, b = row.get(k), metrics.get(k)
            if a is None or b is None:
                continue
            try:
                a, b = float(a), float(b)
            except (TypeError, ValueError):
                return False
            if not math.isfinite(a) or not math.isfinite(b):
                if math.isfinite(a) or math.isfinite(b):             # a skipped update replays as skipped
                    return False
                continue
            if abs(a - b) > rtol * max(abs(a), abs(b), 1e-12):
                return False
        return True

    def log(self, step: int, metrics: dict) -> None:
        self.run.log({k: v for k, v in metrics.items() if v is not None}, step=step)

    def finish(self, exit_code: int = 0) -> None:
        if self.run is not None:
            files = Path(self.run.dir)                               # <local_dir>/swanlab/run-<time>-<id>
            if exit_code == 0:
                swanlab.finish()
            else:
                swanlab.finish(state="crashed", error=f"exit code {exit_code}")
            self.run = None
            if self.local_dir is not None:
                with open(self.local_dir / "swanlab" / "finished.txt", "a") as f:
                    f.write(str(files) + "\n")

    def clean_local(self) -> None:
        """Remove the local files of the runs that finished cleanly (listed by :meth:`finish`)."""
        if self.local_dir is None:
            return
        done = self.local_dir / "swanlab" / "finished.txt"
        if not done.exists():
            return
        for line in done.read_text().split():
            d = Path(line)
            if d.parent == self.local_dir / "swanlab" and d.is_dir():
                shutil.rmtree(d)
        done.unlink()


REPLAY_KEYS = ("train/loss", "train/grad_norm", "sys/gpu_shared")    # what check_replay compares


def _number(v) -> bool:
    return isinstance(v, (int, float))                               # (a bool is an int: logged as 0 / 1)


def _same(logged, got) -> bool:
    """``got``, read back from the server, is the number ``logged`` (NaN and an infinity are stored as NaN)."""
    try:
        a, b = float(logged), float(got)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(a):
        return math.isnan(b) or a == b
    return a == b or abs(a - b) <= CONFIRM_RTOL * max(abs(a), abs(b))
