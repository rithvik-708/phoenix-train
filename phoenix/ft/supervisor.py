"""phoenix-run: keep a torchrun job alive across failures, at a smaller world size if need be.

    phoenix-run --nproc 4 --min-nproc 2 --out runs/x -- --config configs/tiny.yaml --steps 500

Each attempt is one `torchrun --standalone --nproc-per-node=W --max-restarts=M` in its own
session. Any rank failing fails the attempt (torchrun tears the group down, or restarts it in
place up to M times); the supervisor then cleans up and relaunches, and the trainer resumes
from the newest valid checkpoint (`--resume auto`, resharding if W changed).

Why restart here and not only through torchrun --max-restarts (spec 3.4 allows both, and
`--torchrun-restarts M` passes through): a relaunch from outside can change W, and it gives
each attempt a launch time, a log and a pid directory, which the restart-time breakdown and the
chaos injector need.

World-size policy: a failure "makes progress" if a newer checkpoint was committed during the
attempt. After `--permanent-after` failures in a row without progress the failure is treated
as permanent (a lost GPU that keeps killing its rank) and W drops by one, down to
`--min-nproc`. The chaos harness can also request a W directly (request_world_size).
"""

from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from phoenix.ft import events
from phoenix.ft.heartbeat import EXIT_HANG

TRAINER_MODULE = "phoenix.train.trainer"


def _is_trainer(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return TRAINER_MODULE.encode() in f.read()
    except OSError:
        return False


def read_latest(ckpt_dir: Path) -> int | None:
    """The newest committed step: what `--resume auto` will try first. Not the LATEST file,
    which a crash between a commit's rename and its LATEST update leaves one step behind."""
    from phoenix.ckpt.format import committed_steps  # torch-free at import

    steps = committed_steps(ckpt_dir)
    return steps[0] if steps else None


class Supervisor:
    def __init__(
        self,
        trainer_args: list[str],
        nproc: int,
        out: str | Path,
        *,
        ckpt_dir: str | Path | None = None,
        min_nproc: int = 1,
        max_failures: int = 20,
        permanent_after: int = 3,
        torchrun_restarts: int = 0,
        env: dict[str, str] | None = None,
        quiet: bool = False,
        entry: list[str] | None = None,
    ) -> None:
        if not 1 <= min_nproc <= nproc:
            raise ValueError(f"need 1 <= min_nproc <= nproc, got {min_nproc}, {nproc}")
        self.trainer_args = list(trainer_args)
        self.nproc0 = nproc
        self.world_size = nproc
        self.min_nproc = min_nproc
        self.out = Path(out)
        self.ckpt_dir = Path(ckpt_dir) if ckpt_dir else self.out / "ckpt"
        self.max_failures = max_failures
        self.permanent_after = permanent_after
        self.torchrun_restarts = torchrun_restarts
        self.env = dict(env or {})
        self.quiet = quiet
        self.entry = entry or ["-m", TRAINER_MODULE]  # tests swap in a stand-in script
        self.events_path = self.out / "events.jsonl"
        self.piddir = self.out / "ft" / "pids"
        self.logdir = self.out / "logs"
        self.attempt = -1
        self.failures = 0
        self._lock = threading.Lock()
        self._requested: tuple[int, str] | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._stopping = threading.Event()
        self.done = threading.Event()
        self.returncode: int | None = None

    # ------------------------------------------------------------------ control (any thread)
    def request_world_size(self, w: int, reason: str) -> None:
        """Relaunch at W=w after the current attempt ends (the caller then kills a rank)."""
        with self._lock:
            self._requested = (w, reason)

    def stop(self) -> None:
        """End the run: kill the current attempt and don't relaunch."""
        self._stopping.set()
        self._kill_attempt()

    def live_pids(self) -> dict[int, int]:
        """rank -> pid of the current attempt's trainer processes that are alive."""
        out = {}
        for f in self.piddir.glob("rank*.pid"):
            try:
                pid_s, att = f.read_text().split()
                rank = int(f.stem.removeprefix("rank"))
            except (OSError, ValueError):
                continue
            if att.split(".")[0] == str(self.attempt) and _is_trainer(int(pid_s)):
                out[rank] = int(pid_s)
        return out

    def emit(self, event: str, **fields: Any) -> None:
        events.emit(self.events_path, "supervisor", event, **fields)

    def _say(self, msg: str) -> None:
        if not self.quiet:
            print(f"[phoenix-run] {msg}", file=sys.stderr, flush=True)

    # ------------------------------------------------------------------ attempts
    def _command(self, w: int) -> list[str]:
        return [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={w}",
            f"--max-restarts={self.torchrun_restarts}",
            *self.entry,
            *self.trainer_args,
            "--out",
            str(self.out),
            "--ckpt-dir",
            str(self.ckpt_dir),
        ]

    def _kill_attempt(self) -> None:
        """SIGKILL torchrun and every rank of the current attempt. Ranks are killed by pid:
        torchrun starts them in their own sessions, and a SIGSTOPped rank ignores the SIGTERM
        torchrun would send. Checkpoint writers follow their rank (PR_SET_PDEATHSIG)."""
        p = self._proc
        if p is not None and p.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(p.pid, signal.SIGKILL)
        for pid in self.live_pids().values():
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)

    def _launch(self, w: int) -> subprocess.Popen[bytes]:
        self.attempt += 1
        shutil.rmtree(self.piddir, ignore_errors=True)
        self.piddir.mkdir(parents=True)
        self.logdir.mkdir(parents=True, exist_ok=True)
        launch_t = time.time()
        env = {
            **os.environ,
            **self.env,
            events.EVENTS_ENV: str(self.events_path),
            events.ATTEMPT_ENV: str(self.attempt),
            events.LAUNCH_T_ENV: repr(launch_t),
            events.PIDDIR_ENV: str(self.piddir),
        }
        log = open(self.logdir / f"attempt{self.attempt}.log", "wb")  # noqa: SIM115
        self.emit("launch", attempt=str(self.attempt), world_size=w, launch_t=launch_t)
        self._say(f"attempt {self.attempt}: torchrun W={w}")
        try:
            return subprocess.Popen(
                self._command(w),
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            log.close()

    def _reason(self, rc: int) -> str:
        """torchrun exits 1 whichever rank failed and why; a watchdog's report says more."""
        if rc == 0:
            return "ok"
        mine = str(self.attempt)
        for e in events.read(self.events_path):
            att = str(e.get("attempt", "")).split(".")[0]
            if e.get("event") == "hang_detected" and att == mine:
                return "hang"
        return "hang" if rc == EXIT_HANG else f"exit {rc}"

    def run(self) -> int:
        try:
            rc = self._run()
        finally:
            self.done.set()
        self.returncode = rc
        return rc

    def _run(self) -> int:
        since_progress = 0
        while True:
            with self._lock:
                if self._requested is not None:
                    w, why = self._requested
                    self._requested = None
                    if w != self.world_size:
                        self.emit("world_size_change", old=self.world_size, new=w, reason=why)
                        self.world_size = w
            before = read_latest(self.ckpt_dir)
            self._proc = self._launch(self.world_size)
            rc = self._proc.wait()
            self._kill_attempt()  # stragglers: stopped ranks, ranks torchrun lost track of
            after = read_latest(self.ckpt_dir)
            reason = self._reason(rc)
            self.emit("exit", attempt=str(self.attempt), returncode=rc, reason=reason, latest=after)
            if rc == 0:
                self._say(f"attempt {self.attempt} finished")
                return 0
            if self._stopping.is_set():
                return rc
            self.failures += 1
            progressed = after is not None and (before is None or after > before)
            since_progress = 0 if progressed else since_progress + 1
            self._say(
                f"attempt {self.attempt} failed ({reason}); checkpoint {before} -> {after}; "
                f"failure {self.failures}/{self.max_failures}"
            )
            if self.failures >= self.max_failures:
                self.emit("give_up", failures=self.failures)
                return rc
            if since_progress >= self.permanent_after and self.world_size > self.min_nproc:
                with self._lock:
                    if self._requested is None:
                        self._requested = (
                            self.world_size - 1,
                            f"{since_progress} failures in a row without a new checkpoint",
                        )
                since_progress = 0


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if "--" in argv:
        i = argv.index("--")
        own, trainer_args = argv[:i], argv[i + 1 :]
    else:
        own, trainer_args = argv, []
    ap = argparse.ArgumentParser(
        prog="phoenix-run",
        description="Run the trainer under torchrun; restart on failure. "
        "Trainer arguments go after --.",
    )
    ap.add_argument("--nproc", type=int, required=True)
    ap.add_argument("--min-nproc", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--max-failures", type=int, default=20)
    ap.add_argument("--permanent-after", type=int, default=3)
    ap.add_argument("--torchrun-restarts", type=int, default=0)
    args = ap.parse_args(own)
    sup = Supervisor(
        trainer_args,
        args.nproc,
        args.out,
        ckpt_dir=args.ckpt_dir,
        min_nproc=args.min_nproc,
        max_failures=args.max_failures,
        permanent_after=args.permanent_after,
        torchrun_restarts=args.torchrun_restarts,
    )

    def on_signal(signum: int, frame: Any) -> None:
        sup.stop()

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    sys.exit(sup.run())


if __name__ == "__main__":
    main()
