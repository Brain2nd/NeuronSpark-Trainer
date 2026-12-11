# NeuronSpark-Trainer

[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)

The trainer of [NeuronSpark](https://github.com/Brain2nd/NeuronSpark) language models: streaming data lines built from
the open MiniCPM corpora, the training step as CUDA graphs, exact resume from any checkpoint, trunk and branch lines,
one continuous SwanLab record per line, and a supervisor that keeps a line running unattended.  One package, one command:
`nstrain`.

## Installation

Requirements: a Linux host with an NVIDIA datacenter Blackwell GPU (B200, GB200, B300, GB300), Python ≥ 3.10, and an
environment with NeuronSpark's requirements (PyTorch 2.9.1, Triton 3.5.1) plus `numpy`, `safetensors`, `swanlab`,
`tokenizers`, `pyarrow` and `huggingface_hub`.  The package declares no dependencies of its own, so installing it never
changes a pinned version.

```bash
pip install --no-deps -e .
```

Host settings go into `~/.nstrain/host.json` (or the file named by `$NSTRAIN_HOST`), read by every command before
anything else:

```json
{"neuronspark": "/path/to/NeuronSpark",
 "env": {"TRITON_PTXAS_PATH": "/usr/local/cuda/bin/ptxas"},
 "work_root": "/data/lines",
 "tokenizer": "/data/tokenizer/tokenizer.json",
 "calibration_from": "/data/lines/trunk/state.json",
 "notify": "/usr/local/bin/notify-training"}
```

`notify` (optional) is run with an event in JSON on stdin when a line finishes, fails, gets stuck, is restarted by the
watchdog or after a signal it did not send, stops because the disk is full, waits for data or for the GPU longer than
the watchdog interval, when its data preparer or its backup's upload keeps failing, or when the supervisor itself
fails.

## Concepts

* A **data line** is a directory of pre-tokenized data consumed in fixed-size **cycles**: each cycle is downloaded,
  tokenized, trained on and deleted.  Its mixture schedule is append-only; every input is pinned (dataset revisions,
  file and document order, tokenizer), every cycle has a permanent manifest, so any cycle can be rebuilt exactly.
  The **trunk** grows until a source's data are used up (an error, not a second pass: `max_epochs` 1, every token
  is trained once); a **branch** is forked from the state after a trunk cycle and has its own schedule and length.
* The **mix is representative at every level**: every update holds each source within two samples of its recipe
  share; every cycle and every segment of it hold every stratum of a source (its subdirectories: languages, crawl
  dumps, L3 sub-types; or its files, for a corpus whose files are kinds of data) at its share of the source's tokens,
  taken from the stratum's open files (all of each but the few left open for the next cycles, which give the rest in
  proportion to their sizes) and cut at document ends; a file's documents are
  shuffled at tokenization, each written in the **frame** of the line's tokenizer, `[bos] document eos` (the
  tokenizer's own start and end tokens, read from its `tokenizer_config.json`, template and chat templates when the
  line is created, declared with `nstrain data init --frame` only where those files leave them open:
  `<s> document </s>` for MiniCPM5's; the frame is recorded in the line's state, in every
  stream, manifest and held-out index and in every checkpoint, and data or a checkpoint of another frame is refused),
  and encoded as the tokenizer's own files encode a text, as MiniCPM encodes its own corpora: the string of a token of
  the tokenizer's added vocabulary written in a document encodes as that token -- the `<|im_start|>` / `<|im_end|>` of
  the chats and the `<|fim_...|>` of the fill-in-the-middle code in the InfLLM-V2 data, and as well `<param` of
  `/// <param name=...>` in C#, `<function` of `#include <functional>` in C++, `"<s>"` in Python strings and `/think`
  in paths (openbmb/InfLLM-V2-data-5B, MiniCPM's pretokenized corpus, holds the token ids of every such string; such
  tokens are about 127 of every million tokens of UltraData-Code L2, 126 of Stack v3 and 770 of the InfLLM-V2 data,
  mostly its chat markers, measured over every held-out document of the 15 sources); the trainer reads each
  source's windows of a segment in a random order.  1 % of every file's documents (5 % of the InfLLM-V2 data's; by a hash of their text, the same
  in every line) are held out and never trained on as documents of that source (a text that is also in another
  source, e.g. quoted inside an L3 row, is held out or trained there by that source's own hash); each
  source's validation rows come from those of every stratum, and its loss weights its strata by their shares;
  `val_<L>/mix` weights the sources by the recipe.  Every validation also probes the dendritic neuron layers on
  its rows (`val_<L>/dendritic/...`, over every dendritic head and per layer): `retention_p50`, the median head's
  retention over the row (`exp(A Σ dt)`, what is left of a compartment's potential at the row's first token after its
  last); `retention_frac_gt_0.9`, the fraction of slow-leak heads; `retention_max` and `retention_frac_gt_0.5`, the slowest
  head's retention and the fraction of the heads above 0.5 (the tail below the slow-leak heads);
  `retention32k_frac_gt_0.5`, the fraction of the heads that would keep half of it over 32K tokens at the row's mean
  step; `tau_p50`, `tau_p90`, `tau_max`, the heads' e-fold lengths in tokens at the row's mean step (the row length
  over the row's decay exponent `-A Σ dt`; readable where the retention underflows); `firing`, the mean firing rate;
  and at the rows' document boundaries (an end token through the next document's first token: the two tokens, with
  the start token between them in a frame that has one; a boundary the row cuts off is none): `boundaries`, their
  count, and when it is not 0, `boundary_retention_p50` and `boundary_retention_max`, the median and the slowest head's
  retention across a boundary (`exp(A Σ dt)` over its tokens, what is left of the old document's potential after the
  new one's first token), `boundary_step_ratio_p50` and `boundary_step_ratio_max`, the heads' mean step over a
  boundary's tokens over their mean step at the other tokens (neither an end token, a start token nor the token after
  one; well above 1: a head that flushes its compartments at the boundaries).
  The hippocampal layers are probed on the same rows (`val_<L>/hippocampal/...`, per layer and over the model):
  `decay_tau_p50/p90/max`, the decay channels' e-fold lengths in tokens; `clock_tau_head<h>` (per layer) and
  `clock_tau_p50/max`, the tokens over which a head's pool clock runs one e-fold; `clock_boundary_step_ratio`, the
  clock's mean increment over a document boundary's tokens over its increment at the other tokens; `write_head<h>`
  (per layer) and `write_p50/max`, the mean write tag of a head; the firing rates `gate_firing`, `ffn_in_firing`,
  `ffn_gate_firing`, `ffn_up_firing`; the copy arbitration's `copy_pi`, `novelty`, `read_gain`; the PKM read's `pkm_entropy`,
  `pkm_slots_used`, `pkm_gate`; `rope_ext_q_head<h>` / `rope_ext_k_head<h>` (per layer) and `rope_ext_q_p50/max`,
  `rope_ext_k_p50/max`, the share of a head's query / key energy in the RoPE pairs whose wavelength exceeds the
  training row length (against `rope_ext_pairs_frac`, the share of all pairs that are such); `attn_dist_bin<k>`
  (per layer and over the model), the pool read's weight by distance for the queries of a row's last
  training-length positions -- bin 0 the query's own event, bin k the events 2^(k-1) to 2^k - 1 back --,
  `attn_beyond_train_head<h>` (per layer) and `attn_beyond_train_p50/max`, the weight on events the training length
  or more back (0 on rows of the training length; on the long rows, what is read from beyond it), and
  `attn_mean_log2_head<h>` / `attn_mean_log2_p50/max`, the weight-mean of log2(1 + distance); the weights are
  recomputed from the heads' queries, keys, clocks and induction matches as the pool-read operator defines them, on
  every second validation micro-batch and every fourth long row; `attn_entropy_head<h>` / `attn_entropy_p50/max`,
  the entropy of those weights.  `val_<L>/docpos/bin<k>` is the loss by the target's position in its document (bin
  0 the document's first token, predicted from the frame's start token (without one, from the end token before it),
  bin k the tokens 2^(k-1) to 2^k - 1 after
  it; the tokens of a document the row cuts into are left out, `docpos/tokens_frac` the share of the document tokens
  and end tokens counted): what each doubling of a document's context is worth.  The start tokens are targets of the
  training loss too, each predicted from the end token before it, and every loss the trainer reports counts them as
  the step does: every row's `train/loss`, `train/ce` and `train/aux` are the loss the step minimises, and
  `val_<L>/<source>`, `/mix` and `/mean` (the long rows' and the moving average's too) the held-out loss over every
  target; `docpos/start` is the start tokens' own loss and `docpos/start_frac` their share of the targets.  On the
  long rows `val_<P>/dendritic/retention_seg<k>_p50/max`
  is the retention from the row's first token to the end of segment k, the decay curve of the row's start past the
  training length.  Every validation
  also summarises the optimizer's state per parameter group (`opt/<group>/param_norm`, `m_norm`, `grad_rms`,
  `update_norm`, `update_ratio`: the size of the step AdamW takes next over the weights' norm) and per layer
  (`opt/layer<NN>/param_norm`, `update_norm`, `update_ratio`; the other parts of the model by name).  With `ema`
  set, the parameters' moving average (`"ema": {"horizon_tokens": 2e9, "from_tokens": 2e9}`: the average moves by
  update tokens / horizon per update, starting as a copy of the parameters at `from_tokens`; one more flat buffer
  and one more read-write of it per update) is validated beside them: `ema/val_<L>/<source>`, `/mix`, `/mean` on
  every row of the training length and `ema/val_<P>/...` on one long row per source -- the reading a learning-rate
  decay would give, at every validation, without decaying (Zhang et al., 2410.21676 train with a constant rate and
  evaluate the average).  Every row also carries the gradient norm of every layer (`train/grad_norm/layer<NN>`, the
  other parts of the model by name): one fused pass over the gradient buffers, the same pass that gives the groups'.
  Nothing is computed in the training step beyond the loss terms and the gradient norms (and the average's move);
  the metric set is versioned (`metrics` in `run.json`, the code's
  `METRICS_VERSION`): a trainer computing another set does not start a line, so a line's readings are decided before
  it starts, not patched along the way.
  When the model's longest context (`rope_max_seq_len`) exceeds the training length, every validation also runs
  the long-row probe on each source's held-out rows of that length, one row at a time: `val_<P>/<source>`, `/mix`,
  `/mean` (the loss at the long length), `val_<P>/pos/seg<k>` (the recipe-weighted loss by position, in segments
  of the training length) and `/pos/last_over_first`, and the dendritic probe over the long rows (`val_<P>/dendritic/...`,
  with the firing rate by segment).  One row of each probe runs before every capture (its memory and kernels), and
  its readings are printed.  The row of an update that validated is printed to `run.log` whatever `print_every`.
* A **training line** is a directory: `run.json` (its configuration) and everything the line produces.  Every command
  takes this directory.

```
<run>/run.json          the configuration (every field is documented in nstrain/config.py)
<run>/checkpoints/      u<update>/ and latest
<run>/run.log           the trainer's and the supervisor's output
<run>/supervisor.out    the background supervisor's own output (start-up errors)
<run>/heartbeat         time, update, stage and pid of the trainer
<run>/tracker_run.json  the line's SwanLab run
<run>/supervisor.json   supervisor state: pids, launches, failures, last event
<run>/STOP              a stop request
<run>/branches.json     the branches forked from this line
<run>/backup/           the Hugging Face backup: its key, what the repository holds, the uploads' log
```

## Usage

```bash
# a data line (trunk): pinned revisions, calibration, held-out streams
nstrain data init --work /data/lines/trunk --cycle-tokens 2e10
nstrain data val --work /data/lines/trunk

# a training line from a model preset (ns-2b, ns-4b, ns-1p3b, tiny-32k)
nstrain new runs/trunk --model ns-2b --data /data/lines/trunk --peak-lr 3e-4
# ... with a batch-size ramp whose weight decay follows the batch (0.1 at 1M tokens per update)
nstrain new runs/trunk --model ns-2b --data /data/lines/trunk \
    --tokens-per-update '[{"from":0,"to":4.7e9,"tokens":262144},{"from":4.7e9,"to":null,"tokens":393216}]' \
    --weight-decay-batch 1048576 --ema-horizon-tokens 2e9
nstrain tune runs/trunk                     # the fastest micro-batch shape of every length that fits the GPU
nstrain check runs/trunk                    # every start check, without a GPU

# run it: the trainer and the line's data preparer under one supervisor, in the background, independent of the
# login (closing the ssh session does not stop it); --foreground keeps the supervisor in the terminal
nstrain run runs/trunk
nstrain status runs/trunk

# stop with a checkpoint: at the next update, or exactly at the end of a data cycle
nstrain stop runs/trunk
nstrain stop runs/trunk --at-cycle-end 1

# a branch from the trunk's end of cycle 1: decay at 4K, then 32K long context
nstrain branch runs/b1 --from runs/trunk --at-cycle 1 --plan decay:10e9,long:2e9 --data /data/lines/b1
nstrain run runs/b1

# continue from an earlier checkpoint as a new SwanLab run (its config names the run it supersedes); a branch's
# fork update starts the branch from its fork point again
nstrain rollback runs/trunk --to 30000
nstrain run runs/trunk

# a backup on Hugging Face (see Backup): a key turns it on, with `new` or `run`
nstrain run runs/trunk --hf-key hf_...
nstrain backup runs/trunk --latest          # the newest checkpoint now, before a planned move
nstrain restore <account>/trunk-backup --hf-key hf_...     # on another host, at the same paths
nstrain run runs/trunk

# throughput of one shape (and its kernel-time breakdown with --profile)
nstrain bench --model ns-2b --seq-len 32768 --rows 1 --accum 32 --ac dendritic
```

A setting a line keeps for its whole life (tokens per update, optimizer, seeds, data and held-out lines, SwanLab project)
is changed on purpose by editing `run.json` and listing the key in `allow_changes`; otherwise the line refuses to
start.  The schedule only grows at its end.

## Training

* **Updates.** Every optimizer update has one sequence length and the tokens of `tokens_per_update`: one number, or
  a **batch-size ramp** -- pieces by the tokens trained (`[{"from": 0, "to": 4.7e9, "tokens": 262144}, ...]`,
  append-only like the schedule), after the finding that the loss-optimal batch grows with the data as a power law
  (Bergsma et al., 2505.13738; Zhang et al., 2410.21676); the loss is the mean over the update's tokens.  With
  `optimizer.weight_decay_batch` set, an update's weight decay is `weight_decay` times its tokens over that batch,
  so the AdamW time scale in tokens does not move with the batch (the rate does not change).  The batch of an update
  is read at the data line's token count (the cycle's start token plus its updates so far), so a cycle's updates
  are fixed by its manifest and the pieces; a larger batch needs no new capture (the micro-batches' loss scale is a
  device scalar).  Each length has its own micro-batch rows and activation recomputation (`lengths` in
  `run.json`), chosen by `nstrain tune` before the first update: the fastest setting whose peak memory fits the GPU
  with a small margin, so the GPU's memory is used, not left idle.  Updates never span a cycle end or a change of sequence length, so every cycle end is an update
  boundary and an exact fork point.
* **Step.** Three CUDA graphs per shape: micro-batch forward and backward (gradients accumulated into flat buffers),
  the global gradient norm, and the clipped AdamW update (one Triton kernel per parameter group).  An update whose
  gradient norm is not finite is skipped without touching weights or optimizer state.
* **Learning rate.** Warmup, constant and decay pieces over tokens trained; a branch continues the trunk's schedule up
  to the fork and decays from there.  The optimizer state continues across sequence-length changes.
* **Checkpoints.** Weights and optimizer state in fp32 (the parameters' moving average with it, when kept), the
  data position (cycle, sample, manifest sha256, the sample order's digest), the full
  configuration, the code versions and the SwanLab run; written in the background, hashed (blake2b) and renamed
  atomically.  Each cycle end, each change of sequence length and the start of a line are kept checkpoints.
* **SwanLab.** One run per line on SwanLab Cloud (reachable from mainland China and from outside it); a resumed line
  continues its run (the replayed updates are compared with the server's copy; updates the server never received
  before a crash are sent again from the checkpoint, so the curve has no hole), a rollback starts a new run of the old
  run's name backfilled from it, a branch starts a new run backfilled from its parent; a branch that is its parent
  continued in another form (`continue_parent` in `run.json`: a change of frame) goes on in the parent's run after the
  fork update (the rows of the parent's checkpoints that the server never received are sent first; `CONTINUED.json` in
  the parent's run directory then keeps the parent from training again; a rollback of it, to its fork point too, keeps
  `continues` in the new run's config and names the new run in `CONTINUED.json`).  Every resume gives the run's configuration
  again.  Until 2026-12-05 the trainer logged to
  Weights & Biases (not reachable from mainland China); the runs logged there stay on W&B as they were, e.g. the 2B
  trunk's first 31.5B tokens at https://forge.coreweave.com/wandb/brain2nd/ns-pretrain/runs/3wyvdeuf, which continues
  on SwanLab under the same run id (https://swanlab.cn/@Brain2nd/ns-pretrain/runs/3wyvdeuf).  A line logged to W&B
  moves to SwanLab with `nstrain tracker-import RUN`: every value is copied and read back, nothing on W&B changes.
* **Determinism.** The same data, state and shape give the same update: a line resumed in the same GPU mode
  reproduces the updates of an uninterrupted one (the checkpoint records the sample order's digest; a resume with
  another order is refused).  Beside other processes (a reserve set, and they are there) the line trains with the lengths' `shared`
  shapes (another micro-batch split of the same update: the same data, equal up to rounding) and goes back to its
  own shapes once they have left.
* **GPU memory.** The trainer's arena (one memory pool) holds all of the GPU's memory in large blocks -- but a 4 GiB
  slack for what a capture creates outside the allocator, and, beside other processes, what they may still take --
  and every allocation of an engine's warm-up and capture and of the validation rows of any length is served from
  them (a pool that takes blocks from the driver as they are asked for holds none larger than the largest allocation
  so far: the long rows' allocations are larger than any of a training step's).
* **One line per GPU.** The GPU lease is the trainer's: between a trainer's crash and its relaunch (seconds) another
  line's supervisor waiting for the GPU may take it.  Lines that share a GPU wait for each other; none has priority.
* **A line on several GPUs.** `NSTRAIN_GPUS=N` (with `CUDA_VISIBLE_DEVICES` naming at least N GPUs of one host) in the
  environment of `nstrain run`: the trainer leads N data-parallel replicas of the step (`nstrain.replicas`,
  `nstrain.data_parallel`), one follower process per further GPU, each running 1 / N of an update's micro-batches;
  the gradients are summed inside the step.  The line's settings do not change (the same tokens per update, the same
  micro-batch rows; an update's micro-batches must divide by N), and a checkpoint holds the whole state whatever N
  wrote it: a line continues on another N.  Before every checkpoint the replicas are compared bit for bit (a
  difference ends the run before anything is written), and before the first update of a start their loss on one
  micro-batch.  `NSTRAIN_REPLICA_CPUS="0-47,96-143;48-95,144-191"` puts each replica on the CPUs of its GPU's NUMA
  node.  Not beside other processes (`guards.share_reserve_gb`).  The moving average (`ema`) is kept on every replica.

## Recovery

| Event | What happens |
|---|---|
| The ssh login ends, the terminal closes | nothing: the supervisor (and `nstrain data run-preparer`) runs in its own session without a terminal; where systemd-logind would end the login's processes anyway (killing them at logout or when the session is idle, or a user manager without linger), the start is refused with the `systemd-run` command that runs it as a system service |
| The trainer crashes or is killed | the supervisor resumes the line from its newest checkpoint (data position, optimizer state, SwanLab run); it stops after 5 failures in a row without progress.  A trainer stopped by a SIGTERM that did not come from the supervisor checkpoints and is relaunched (`nstrain stop` stops the line) |
| The GPU hangs (no heartbeat for 30 min) | the trainer is killed and restarted; if it does not exit, the supervisor stops and reports it |
| Another process appears on the GPU | with `guards.share_reserve_gb` set the line goes on beside it, inside the same process (no restart: weights, optimizer state, the data position and the SwanLab run stay as they are): at the check that sees it (`guards.gpu_check_every` updates) the trainer releases its engine and arena, holds at once all of the GPU's memory but what the other processes may still take -- the reserve less what they use, adjusted at every check from then on: they cannot grow past the reserve (an allocation past it fails in them) -- and captures each length's `shared` shape (measured for that reserve by `nstrain tune --shared`; a start without one is refused) in the new arena (`nstrain.gpu.Arena`); what it holds stays held, but for a 4 GiB slack it gives back while it captures an engine; what they free is held again only past their reserve (the free memory is read between two readings of theirs).  The memory is free for anything to take only in the gap between the close of the old arena and the hold of the new one (one round of cudaFree / cudaMalloc).  Once they have been gone for 3 checks the line takes the GPU back the same way and trains with its own shapes again, so it runs at full speed whenever it is alone.  When they use more than the reserve and the shapes' margin -- at a start, at a check, or taken in that gap so that the capture beside them runs out of memory -- the trainer checkpoints and exits, and the supervisor relaunches it once they fit or the GPU is free.  Without a reserve the trainer checkpoints and exits, and the supervisor waits until the GPU is free.  A crash while another process is (or was at the trainer's last check) on the GPU is not counted as a failure; after 3 crashes beside them without progress the line waits for a free GPU |
| A checkpoint write is interrupted | the partial write is discarded at the next start |
| The data source is unreachable, the preparer crashes | the preparer restarts with backoff and resumes the cycle with the same files; the trainer waits; a long wait or repeated preparer failures are notified |
| The disk fills up | the preparer waits for space; the trainer checkpoints while there is room and stops for the operator |
| SwanLab is unreachable | the start of a run is retried with backoff (2 h by default); during the run the client keeps every row it has not delivered and retries without limit (a 5-minute outage: every row on the server afterwards) |
| A run of non-finite updates | skipped one by one; the line stops after too many in a row |
| The supervisor dies | the trainer stops at the next update boundary with a checkpoint |
| The host is lost (a rented server expires) | with `backup` set, the line continues on another host from the checkpoint of its last validation (`nstrain restore`, see Backup) |

## Backup

A Hugging Face key turns it on: `nstrain new ... --hf-key KEY` or `nstrain run RUN --hf-key KEY` keeps the key in
`<run>/backup/hf_key` (mode 600; never uploaded, never in `run.json`) and sets `run.json`'s `backup` to the repository
`<the key's account>/<line>-backup` (public; created by the first upload).  From then on the supervisor uploads what a
resume needs to that repository at every validation (`validation.every_tokens`), each upload replacing the one before:
the checkpoint written at the validation (weights, optimizer state, `trainer.json`), `run.json` and the line's other run
files, the data line's state (`state.json`, its progress, the cycles' manifests, the file listings) and its streams
(the prepared cycles' and the open files'), the held-out streams and the tokenizer: what the line reads when it
continues on its own host.  A file the repository holds is not sent again (between two uploads: the checkpoint, and a
new cycle's streams once); a stream that is one file under two names (a cycle's hard link to an open file) is sent once.
Also uploaded: the checkpoint a rollback goes back to, the newest one while the repository holds nothing of the line,
and the held checkpoint's `trainer.json` when it is marked kept afterwards.  `nstrain backup RUN --latest` uploads the
newest checkpoint at once (before a planned move).

An upload runs in a process of its own beside the trainer (`nice`; `<run>/backup/upload.log`) and goes on after the
supervisor ends (under a systemd service, the service's end may stop it: the next start uploads it).  It is one
commit, checked file by file after it; then the repository's history is squashed and the files it held before and
no longer holds (the checkpoint before, the streams of released cycles) are deleted, so it holds one copy of one state.
A checkpoint that fails its hash check is not uploaded; a repository that holds another line's backup or files no
backup wrote is refused (a line with `continue_parent` replaces its parent's backup in the parent's repository).  A request to the Hub that gets no byte for 10 min fails (the client sets no timeout of its
own: a stalled connection would hold the upload, and every later one, for good).  A failed upload is started again
after 60 s, doubling to 30 min; three failures in a row are an event.  `nstrain status` shows what the repository
holds.  The key is sent to huggingface.co only.

To continue the line on another host: the same environment (`nstrain restore` prints the library versions that
differ: the data order depends on them), the line's paths free (its run directory, data line, held-out streams and
tokenizer return to the paths they had), the SwanLab key at the path `run.json` names; then `nstrain restore
<account>/<name> --hf-key KEY` and `nstrain run RUN`.  `restore` downloads the repository at one commit, checks every
file against `BACKUP.json`, puts each where it was (the hard links too) and keeps the key for the line's backup; the
trainer continues from the checkpoint as on its own host: data position, optimizer state, SwanLab run.

## Disk space

A line's disk use is bounded.  After every checkpoint only these stay: the checkpoint `latest` names, the kept
checkpoints (start of the line, cycle ends, stage ends: the points a branch or a later stage continues from), and the
newest `checkpoints.keep_last` rolling checkpoints.  Everything else is removed automatically: older rolling
checkpoints, checkpoints of an abandoned continuation, checkpoints set aside by a rollback (once the line has moved
on), partial writes.  Consumed data cycles are deleted by the preparer, also when a line stops.  The SwanLab client's local
files of cleanly finished runs are removed at the next start; logs over 256 MB are rotated.

## Code layout

```
nstrain/cli.py         the command line            nstrain/config.py      run.json
nstrain/trainer.py     the training loop           nstrain/supervise.py   the supervisor
nstrain/checks.py      start checks                nstrain/ops.py         new, branch, rollback, stop, check
nstrain/ckpt.py        checkpoints                 nstrain/tracker.py     SwanLab continuity
nstrain/engine.py      the CUDA-graph step         nstrain/flat_adamw.py  AdamW over flat buffers
nstrain/schedule.py    learning-rate schedules     nstrain/model.py       model presets, construction, groups
nstrain/status.py      status                      nstrain/bench.py       throughput
nstrain/gpu.py         the GPU lease and checks    nstrain/host.py        host settings
nstrain/backup.py      the Hugging Face backup and its restore
nstrain/data/          data lines: sources, mixture, hf, tokenize, work, stream, batches, preparer
nstrain/presets/       model configurations
examples/minicpm-2b/   a 2B line on the open MiniCPM corpora: run.json and the commands
```

## Citation

```bibtex
@article{tang2026neuronspark,
  title={NeuronSpark: A Spiking Neural Network Language Model with Selective State Space Dynamics},
  author={Tang, Zhengzheng and Zhu, Hao and Chen, Zhewei and Tao, Dajiang},
  journal={arXiv preprint arXiv:2603.16148},
  year={2026}
}
```

## License

CC BY-NC-SA 4.0 (see `LICENSE`).
