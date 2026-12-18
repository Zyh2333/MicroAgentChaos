"""Report OpenRCA stages in the batch and per-sample conversation logs."""
from contextlib import contextmanager
from time import perf_counter


def log_progress(session, phase, status, **fields):
    record = {"phase": phase, "status": status, **fields,
              "rounds_used": session.rounds, "tools_used": session.tool_calls}
    print("[OpenRCA] " + " ".join(f"{key}={value}" for key, value in record.items()), flush=True)
    session.emit("openrca_progress", record)


@contextmanager
def progress_stage(session, phase, **fields):
    log_progress(session, phase, "started", **fields)
    started = perf_counter()
    result = {"status": "completed"}
    try:
        yield result
    except Exception as exc:
        log_progress(session, phase, "error", **fields, error=type(exc).__name__,
                     elapsed_seconds=round(perf_counter() - started, 3))
        raise
    else:
        log_progress(session, phase, **fields, **result, elapsed_seconds=round(perf_counter() - started, 3))
