"""ClearML reporting: configuration, dataset statistics and scalars, never models or data.

The task is created with ``output_uri=False`` (no artifact or model upload, whatever
``default_output_uri`` says in clearml.conf) and ``auto_connect_frameworks=False`` (no torch.save hooks,
so checkpoints are not even registered). Nothing but dictionaries and numbers is sent. Without ClearML
credentials, or when the server does not answer its ping, the task runs in offline mode; ``clearml-task --import-offline-session`` can upload the
session later.

Only the main process reports. The ClearML task id is stored in the run directory so a resumed run
continues the same task, without ClearML's automatic iteration offset: scalars use absolute steps.
"""

from __future__ import annotations

import os
from pathlib import Path


def credentials_configured() -> bool:
    if os.environ.get("CLEARML_API_ACCESS_KEY") and os.environ.get("CLEARML_API_SECRET_KEY"):
        return True
    conf = os.environ.get("CLEARML_CONFIG_FILE") or str(Path.home() / "clearml.conf")
    return Path(conf).exists()


def server_reachable(timeout: float = 10.0) -> bool:
    """Whether the configured ClearML API server answers its ping. ClearML itself retries an unreachable or
    failing server (e.g. HTTP 502) without a time limit, which stalls Task.init."""
    import urllib.request

    try:
        from clearml.backend_api import Session

        with urllib.request.urlopen(f"{Session.get_api_server_host().rstrip('/')}/debug.ping", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


class Tracker:
    """A ClearML task, or a no-op when disabled or not on the main process."""

    def __init__(self, task=None):
        self.task = task
        self.logger = task.get_logger() if task is not None else None

    @classmethod
    def start(cls, cfg: dict, run_dir: Path, *, main_process: bool, task_type: str = "training",
              name: str | None = None, id_file: str = "clearml_task_id", log=print) -> Tracker:
        cc = cfg.get("clearml") or {}
        if not main_process or not cc.get("enabled", True):
            return cls(None)
        from clearml import Task

        offline = cc.get("offline")
        if offline is None:
            offline = not credentials_configured()
            if not offline and not server_reachable():
                log("warning: the ClearML server does not answer; reporting offline "
                    "(upload later with clearml-task --import-offline-session)")
                offline = True
        if offline:
            Task.set_offline(True)
        # id_file holds only the online task, so a later online resume continues it even if a resume in
        # between reported offline; offline sessions are listed in id_file + ".offline" for a manual
        # import (clearml-task --import-offline-session, or Task.import_offline_session into that task).
        id_path = Path(run_dir) / id_file
        previous = id_path.read_text().strip() if id_path.exists() else None
        resume = bool(previous) and not offline
        # Task.init hangs while the server fails (seen with HTTP 502); the ping above catches that case.
        # Should it hang anyway, leave the stacks in the log.
        import faulthandler

        faulthandler.dump_traceback_later(120, exit=False)
        task = Task.init(
            project_name=cc.get("project", "czech_llm/students"),
            task_name=name or cfg["name"],
            task_type=getattr(Task.TaskTypes, task_type),
            tags=list(cc.get("tags") or []),
            # Resume: continue exactly the stored task, with iteration offset 0 (an int, not True), since
            # the Trainer callback reports absolute global steps; ClearML's automatic offset would
            # shift every resumed scalar by the last reported iteration.
            reuse_last_task_id=previous if resume else False,
            continue_last_task=0 if resume else False,
            output_uri=False,
            auto_connect_frameworks=False,
            auto_connect_arg_parser=False,
            auto_resource_monitoring=True,
        )
        faulthandler.cancel_dump_traceback_later()
        if offline:
            with open(id_path.with_name(id_path.name + ".offline"), "a") as f:
                f.write(f"{task.id}\n")
            if previous:
                log(f"ClearML: offline session {task.id} belongs to the online task {previous}; import it "
                    f"there once the server is back")
        else:
            id_path.write_text(task.id)
        log(f"ClearML task {task.id} ({'offline' if offline else 'online'}, no model uploads)")
        tracker = cls(task)
        tracker._restore_sigterm(log)
        return tracker

    def _restore_sigterm(self, log=print) -> None:
        """Make SIGTERM terminate the run again. ClearML's own handler (online) runs its exit callback and
        the process then carries on training: `kill` and scheduler preemption were ignored. Ours closes
        the task (bounded) and terminates the process with the default action."""
        import signal

        def handler(sig, frame):
            signal.signal(sig, signal.SIG_DFL)
            log("SIGTERM: closing the ClearML task and stopping")
            self.close(timeout=30, log=log)
            os.kill(os.getpid(), sig)

        try:
            signal.signal(signal.SIGTERM, handler)
        except ValueError:  # not the main thread
            pass

    @property
    def enabled(self) -> bool:
        return self.task is not None

    def configuration(self, name: str, value: dict) -> None:
        if self.task is not None:
            self.task.connect_configuration(value, name=name)

    def scalar(self, title: str, series: str, value: float, step: int) -> None:
        if self.logger is not None:
            self.logger.report_scalar(title, series, value=float(value), iteration=int(step))

    def single(self, name: str, value: float) -> None:
        if self.logger is not None:
            self.logger.report_single_value(name, float(value))

    def text(self, text: str) -> None:
        if self.logger is not None:
            self.logger.report_text(text)

    def close(self, timeout: float = 300.0, log=print) -> None:
        """Close the task, waiting at most `timeout` s: run outputs are already written by then, and a
        ClearML close that stalls (seen once, offline) must not keep the process alive."""
        if self.task is None:
            return
        import threading

        closer = threading.Thread(target=self.task.close, daemon=True)
        closer.start()
        closer.join(timeout)
        if closer.is_alive():
            log(f"warning: ClearML task did not close within {timeout:.0f} s; continuing")


def memory_callback():
    """Adds this rank's peak allocated and reserved CUDA memory (GiB) to every log; listed before the ClearML callback."""
    from transformers import TrainerCallback

    class PeakMemory(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            import torch

            if logs is not None and torch.cuda.is_available():
                logs["peak_memory_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                logs["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)

    return PeakMemory()


def trainer_callback(tracker: Tracker):
    """A transformers TrainerCallback forwarding the Trainer's logs to ClearML scalars."""
    from transformers import TrainerCallback

    class ClearMLScalars(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not state.is_world_process_zero or not logs:
                return
            for key, value in logs.items():
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    continue
                if key.startswith("eval_"):
                    tracker.scalar("eval", key[5:], value, state.global_step)
                elif key.startswith("train_"):  # end-of-training summary
                    tracker.single(key, value)
                else:
                    tracker.scalar("train", key, value, state.global_step)

    return ClearMLScalars()
