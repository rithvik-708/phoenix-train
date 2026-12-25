# Fault-tolerance spike: what torchrun and gloo do when a rank hangs

Week 6 started with a spike (torch 2.16.0+cpu, gloo, `torchrun --standalone
--nproc-per-node=3 --max-restarts=1`, process-group timeout 15 s). Rank 1 was SIGSTOPped
mid-loop while the others kept calling `all_reduce`. Observed:

| Question | Observed |
|---|---|
| Do the other ranks notice a stopped peer? | Only through the process-group timeout: both healthy ranks raised `RuntimeError: ... Timed out waiting 15000ms for recv/send` exactly 15.0 s after the last completed collective. At the default 600 s (or NCCL's 10 min) a hang costs 10 minutes. |
| Does a Python thread run while the main thread waits in a gloo collective? | Yes. A watcher thread kept polling the TCPStore once a second throughout. A watchdog thread on every rank is viable. |
| How fast does torchrun clear a stopped worker? | Slowly. It sent SIGTERM to the stopped rank, waited **30 s** (`Unable to shutdown process ... via 15, forcefully exiting via 9`), then SIGKILLed it. A stopped process doesn't act on SIGTERM. |
| Can workers reach the rendezvous store from a thread? | Yes: a second `TCPStore(MASTER_ADDR, MASTER_PORT, is_master=False)` client works under torchrun, where the agent hosts the store, so it survives any worker stopping. |

Consequences for the design (`phoenix/ft/heartbeat.py`):

- Heartbeat keys in the store, plus a watchdog thread on **every** rank, not only rank 0: a
  stopped rank 0 freezes its own watchdog.
- On a detected hang the watchdog SIGKILLs the silent ranks on its host before exiting. That
  saves torchrun's 30 s SIGTERM grace, which would otherwise land in every hang's restart time.
- The supervisor also SIGKILLs every rank of a finished attempt by pid (from pidfiles). This
  catches stragglers torchrun didn't reap.
- Heartbeat keys are namespaced by attempt (`phoenix/<attempt>/hb/<rank>`): the supervisor
  starts a fresh torchrun, and so a fresh store, per attempt, and torchrun's in-agent
  restarts get a `.N` suffix.

With `--hang-timeout-s 6` on the tiny config (W=2), a SIGSTOPped rank 0 was detected 6.1 s
after the stop. The next attempt was launched 0.4 s later.
