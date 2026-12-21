"""A generation run directory: durable, append-only, resumable.

    run.json          fingerprint (and its parts), the configuration, a log of sessions
    instances.jsonl   sampled instances, appended once each
    records.jsonl     canonical records (accepted / rejected / skipped), appended as they finish
    .lock             held by the writing session

* **One configuration per directory.** The fingerprint covers everything that changes what an
  instance or record is (dataset build, exclusion manifest, task semantics in the catalogue,
  task specs except their size `n`, sampler and generator versions, schema version). A session
  with another fingerprint is refused; use a new directory. Raising `n` is allowed: sampling is
  prefix-stable, so it only adds instances.
* **No silent duplicates.** An instance id that is already stored with other content is an error
  (the sampler changed without a version bump); the same content is skipped. A record id that is
  already stored is an error unless the caller retries it explicitly (`replace=True`, e.g. a
  rejected teacher record); then the latest record wins and its `attempt` is counted up.
* **Resumable.** Each line is written and flushed as it is produced; a run that stops is resumed
  by running it again. An incomplete last line (an interrupted write) is cut off when a session
  opens the directory.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from .schema import canonical_json, sha16


class StoreError(RuntimeError):
    pass


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _repair(path: Path) -> None:
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        path.write_bytes(data[:data.rfind(b"\n") + 1])


def _read(path: Path):
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            if not line.endswith("\n"):         # an interrupted write; a session cuts it off
                return
            yield json.loads(line)


class RunStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.run_json = self.root / "run.json"
        self.instances_path = self.root / "instances.jsonl"
        self.records_path = self.root / "records.jsonl"
        self._lock = None
        self._inst: dict[str, str] = {}          # id -> content hash
        self._inst_list: list[dict] = []
        self._rec: dict[str, dict] = {}
        self._by_inst: dict[str, list[str]] = {}  # instance id -> its record ids (in write order)
        self._bulk = 0                            # > 0: appends are synced once, at the end of bulk()
        self._dirty: set[Path] = set()

    # ------------------------------------------------------------------ session
    def open(self, fingerprint_parts: dict, config: dict | None = None, command: str = "") -> "RunStore":
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = open(self.root / ".lock", "w")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise StoreError(f"{self.root} is in use by another session") from None
        fp = sha16(fingerprint_parts)
        if self.run_json.exists():
            run = json.loads(self.run_json.read_text(encoding="utf-8"))
            if run["fingerprint"] != fp:
                changed = sorted(k for k in set(run["fingerprint_parts"]) | set(fingerprint_parts)
                                 if canonical_json(run["fingerprint_parts"].get(k)) != canonical_json(fingerprint_parts.get(k)))
                raise StoreError(f"{self.root} belongs to another configuration (changed: {changed}); "
                                 "use a new directory")
        else:
            run = {"fingerprint": fp, "fingerprint_parts": fingerprint_parts, "config": config,
                   "created": now_iso(), "sessions": []}
        run["config"] = config if config is not None else run.get("config")
        run["sessions"].append({"started": now_iso(), "command": command})
        self._write_run(run)
        self.fingerprint = fp
        for p in (self.instances_path, self.records_path):
            _repair(p)
        for inst in _read(self.instances_path):
            self._inst[inst["instance_id"]] = sha16(inst)
            self._inst_list.append(inst)
        for rec in _read(self.records_path):
            self._index_record(rec)
        return self

    def _index_record(self, rec: dict) -> None:
        if rec["record_id"] not in self._rec:
            self._by_inst.setdefault(rec["instance_id"], []).append(rec["record_id"])
        self._rec[rec["record_id"]] = rec

    def _write_run(self, run: dict) -> None:
        tmp = self.run_json.with_suffix(".tmp")
        tmp.write_text(json.dumps(run, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.run_json)

    def close(self, summary: dict | None = None) -> None:
        if summary is not None:
            run = json.loads(self.run_json.read_text(encoding="utf-8"))
            run["sessions"][-1].update(finished=now_iso(), summary=summary)
            self._write_run(run)
        if self._lock:
            fcntl.flock(self._lock, fcntl.LOCK_UN)
            self._lock.close()
            self._lock = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------ data
    def _append(self, path: Path, obj: dict) -> None:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            f.flush()
            if self._bulk:
                self._dirty.add(path)
            else:
                os.fsync(f.fileno())

    @contextlib.contextmanager
    def bulk(self):
        """Many appends with one fsync per file at the end (a step over thousands of jobs). A
        crash inside loses at most the unsynced tail, which the next session redoes: a cut last
        line is repaired on open, and the teacher ledger re-issues what it has not recorded."""
        self._bulk += 1
        try:
            yield self
        finally:
            self._bulk -= 1
            if not self._bulk:
                for path in sorted(self._dirty):
                    with open(path, "a", encoding="utf-8") as f:
                        os.fsync(f.fileno())
                self._dirty.clear()

    def add_instance(self, inst: dict) -> bool:
        """Store a new instance; False if the same instance is already stored."""
        self._require_session()
        h = sha16(inst)
        old = self._inst.get(inst["instance_id"])
        if old is not None:
            if old != h:
                raise StoreError(f"instance {inst['instance_id']} is stored with other content "
                                 "(a sampler changed without a version bump?)")
            return False
        self._append(self.instances_path, inst)
        self._inst[inst["instance_id"]] = h
        self._inst_list.append(inst)
        return True

    def add_record(self, rec: dict, replace: bool = False) -> None:
        self._require_session()
        old = self._rec.get(rec["record_id"])
        if old is not None:
            if not replace:
                raise StoreError(f"record {rec['record_id']} is already stored ({old['validation']['status']})")
            rec = {**rec, "attempt": old.get("attempt", 1) + 1}
        if rec["instance_id"] not in self._inst:
            raise StoreError(f"record {rec['record_id']}: its instance is not stored")
        self._append(self.records_path, rec)
        self._index_record(rec)

    def _require_session(self) -> None:
        if self._lock is None:
            raise StoreError("open the store first")

    def instances(self) -> list[dict]:
        return list(self._inst_list)

    def records(self) -> dict[str, dict]:
        return dict(self._rec)

    def has_record(self, record_id: str) -> bool:
        return record_id in self._rec

    def records_of(self, instance_id: str) -> list[dict]:
        """The records of one instance, oldest first (an index: no scan over all records)."""
        return [self._rec[r] for r in self._by_inst.get(instance_id, ())]


def read_records(root: str | Path) -> dict[str, dict]:
    """Latest record per id, read-only (no session needed)."""
    out = {}
    for rec in _read(Path(root) / "records.jsonl"):
        out[rec["record_id"]] = rec
    return out


def read_instances(root: str | Path) -> list[dict]:
    return list(_read(Path(root) / "instances.jsonl"))
