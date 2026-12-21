"""Durable, resumable results of one run: an output directory with

    run.json        the settings and fingerprint of the run, and a log of its sessions
    results.jsonl   one record per finished request attempt-sequence, appended as it completes
    .lock           held while a session writes

A request is *done* when its latest record has status `ok` or `truncated`. A rerun sends only
the requests that are not done (missing or failed) and appends their new records; earlier
successful outputs are never repeated or overwritten. The latest record of each id wins.

A directory belongs to one configuration (fingerprint) and one request set: a session with other
settings, or a request whose content changed under the same id, is refused.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

DONE = ("ok", "truncated")


def request_sha256(req: dict) -> str:
    return hashlib.sha256(json.dumps(req, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class StoreError(RuntimeError):
    pass


RESUME_FIELDS = ("id", "status", "request_sha256", "error")


def read_results(path: Path, fields: tuple[str, ...] | None = None) -> dict[str, dict]:
    """Latest record per id (only `fields` of it, if given, to keep resuming a large run cheap).
    A damaged last line (an interrupted write, possibly cut inside a multibyte character) is
    skipped with a warning; a writing session repairs it first (`RunStore.open`)."""
    latest: dict[str, dict] = {}
    if not path.exists():
        return latest
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                if not line.endswith("\n"):        # the last line, cut by an interrupted write
                    print(f"warning: {path}: ignoring an incomplete last line", file=sys.stderr)
                    continue
                raise StoreError(f"{path}:{i}: invalid JSON")
            latest[rec["id"]] = rec if fields is None else {k: rec.get(k) for k in fields}
    return latest


class RunStore:
    def __init__(self, out_dir: str | Path):
        self.dir = Path(out_dir)
        self.results_path = self.dir / "results.jsonl"
        self.meta_path = self.dir / "run.json"
        self._f = None
        self._lock = None
        self._last_sync = 0.0

    # ------------------------------------------------------------------ session

    def open(self, settings: dict, fingerprint: str, session: dict) -> dict[str, dict]:
        """Start a session: check compatibility, lock the directory, and return the latest
        record per id so far."""
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = open(self.dir / ".lock", "w")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise StoreError(f"{self.dir} is in use by another runner (use a separate output directory per replica)")
        meta = self.read_meta()
        if meta is None:
            meta = {"fingerprint": fingerprint, "settings": settings, "created_at": now_iso(), "sessions": []}
        elif meta["fingerprint"] != fingerprint:
            raise StoreError(
                f"{self.dir} holds results of other settings (fingerprint {meta['fingerprint']}, now {fingerprint}).\n"
                f"  stored: {json.dumps(meta['settings'], sort_keys=True)}\n"
                f"  now:    {json.dumps(settings, sort_keys=True)}\n"
                "Use a new output directory for a different configuration.")
        meta["sessions"].append({**session, "started_at": now_iso()})
        self._write_meta(meta)
        self._repair_tail()                 # before the resume state is read
        latest = read_results(self.results_path, RESUME_FIELDS)
        self._f = open(self.results_path, "a", encoding="utf-8")
        return latest

    def _repair_tail(self) -> None:
        """Repair an interrupted last write (no trailing newline): a complete JSON record is kept
        and terminated, anything else (cut mid-record, possibly inside a multibyte character)
        is removed, so that its request is run again."""
        p = self.results_path
        if not p.exists() or not p.stat().st_size:
            return
        with open(p, "rb+") as f:
            size = f.seek(0, os.SEEK_END)
            f.seek(size - 1)
            if f.read(1) == b"\n":
                return
            pos = size
            while pos > 0:                      # find the last newline, reading backwards
                start = max(0, pos - (1 << 20))
                f.seek(start)
                i = f.read(pos - start).rfind(b"\n")
                if i >= 0:
                    keep = start + i + 1
                    break
                pos = start
            else:
                keep = 0
            f.seek(keep)
            tail = f.read()
            try:
                rec = json.loads(tail.decode("utf-8"))
                complete = isinstance(rec, dict) and "id" in rec and "status" in rec
            except (UnicodeDecodeError, json.JSONDecodeError):
                complete = False
            if complete:
                f.seek(size)
                f.write(b"\n")
                print(f"warning: {p}: terminated a complete last record that lacked its newline", file=sys.stderr)
            else:
                print(f"warning: {p}: removing an incomplete last record ({size - keep} bytes); "
                      "its request will be run again", file=sys.stderr)
                f.truncate(keep)

    def write(self, rec: dict) -> None:
        self._f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._f.flush()
        t = time.monotonic()
        if t - self._last_sync > 5:
            os.fsync(self._f.fileno())
            self._last_sync = t

    def close(self, summary: dict | None = None) -> None:
        if self._f:
            self._f.flush()
            os.fsync(self._f.fileno())
            self._f.close()
            self._f = None
        if summary is not None:
            meta = self.read_meta()
            meta["sessions"][-1].update({**summary, "finished_at": now_iso()})
            self._write_meta(meta)
        if self._lock:
            fcntl.flock(self._lock, fcntl.LOCK_UN)
            self._lock.close()
            self._lock = None

    def reparse(self, fn, note: str) -> dict:
        """Re-derive the stored records with `fn(record) -> record` (e.g. the current response
        parser applied to the stored raw response) and rewrite results.jsonl atomically, under the
        lock. Every line is rewritten (not only the latest per id); the previous file is kept as
        results.jsonl.bak.<n>. The change is recorded in run.json (`reparses`)."""
        self._lock = open(self.dir / ".lock", "w")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise StoreError(f"{self.dir} is in use by another runner")
        try:
            meta = self.read_meta()
            if meta is None or not self.results_path.exists():
                raise StoreError(f"{self.dir} has no run")
            self._repair_tail()
            lines = self.results_path.read_text(encoding="utf-8").splitlines()
            out, changed = [], 0
            for line in lines:
                if not line.strip():
                    continue
                rec = json.loads(line)
                new = fn(rec)
                changed += new != rec
                out.append(json.dumps(new, ensure_ascii=False))
            n = len(list(self.dir.glob("results.jsonl.bak.*")))
            backup = self.dir / f"results.jsonl.bak.{n}"
            tmp = self.dir / "results.jsonl.tmp"
            tmp.write_text("".join(x + "\n" for x in out), encoding="utf-8")
            os.replace(self.results_path, backup)
            os.replace(tmp, self.results_path)
            info = {"at": now_iso(), "note": note, "records": len(out), "changed": changed, "backup": backup.name}
            meta.setdefault("reparses", []).append(info)
            self._write_meta(meta)
            return info
        finally:
            fcntl.flock(self._lock, fcntl.LOCK_UN)
            self._lock.close()
            self._lock = None

    # ------------------------------------------------------------------ meta

    def read_meta(self) -> dict | None:
        if not self.meta_path.exists():
            return None
        return json.loads(self.meta_path.read_text(encoding="utf-8"))

    def _write_meta(self, meta: dict) -> None:
        tmp = self.meta_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        tmp.replace(self.meta_path)
