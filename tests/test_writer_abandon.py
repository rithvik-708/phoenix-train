"""A writer whose in-flight dir rank 0 removed (after giving up on the save) reports the save
as abandoned, not as an unexplained FileNotFoundError."""

import io
import json
import mmap
import shutil
from pathlib import Path

from phoenix.ckpt import writer as wr


def test_vanished_inflight_dir_is_reported_abandoned(tmp_path: Path, monkeypatch):
    d = tmp_path / ".inflight-x-00000002-step_00000002"

    def write_rank_file(self, d, fault):
        shutil.rmtree(d)  # rank 0 gave up between our mkdir and our open
        raise FileNotFoundError(str(d / "rank1.bin.tmp"))

    monkeypatch.setattr(wr.Writer, "write_rank_file", write_rank_file)
    out = io.StringIO()
    w = wr.Writer(1, mmap.mmap(-1, 4096), out)
    job = {"op": "save", "seq": 2, "step": 2, "dir": str(d), "rng": None}
    w.serve([json.dumps(job)])
    reply = json.loads(out.getvalue().splitlines()[-1])
    assert reply["status"] == "error"
    assert reply["error"].startswith("abandoned by rank 0"), reply
    assert not d.exists()  # no litter recreated for the .failed marker
