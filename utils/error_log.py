"""Per-visitor error log for the PV-Copilot page.

Every error the page hits -- handled ones (shown to the user as an alert),
unhandled callback exceptions, and failures inside background jobs (PVPRO,
code export) -- is recorded here so the user can open the "Error log" window
and see what went wrong, with the traceback.

Errors are kept in memory, per browser (the `pvtools_client_id` cookie, or the
client IP when there is no cookie), at most MAX_PER_VISITOR each. They are not
persisted and are lost on a server restart.

Usage:
    from utils import error_log
    error_log.record("Column mapping", exc)          # inside a callback
    vid = error_log.current_vid()                     # before starting a thread
    error_log.record("PVPRO fit", exc, vid=vid)      # inside the thread
"""
import threading
import time
import traceback
from collections import OrderedDict, deque

MAX_PER_VISITOR = 50
MAX_VISITORS = 500

_LOCK = threading.Lock()
_STORE = OrderedDict()          # vid -> deque of entries (LRU over visitors)
_TLS = threading.local()


def current_vid():
    """Id of the browser making the current request; inside a background job
    started with bind(), the id that was bound; else "local"."""
    try:
        from flask import has_request_context, request
        if has_request_context():
            vid = (request.cookies.get("pvtools_client_id") or "")[:16]
            if vid:
                return vid
            fwd = request.headers.get("X-Forwarded-For", "")
            return "ip:" + (fwd.split(",")[0].strip() if fwd else (request.remote_addr or "?"))
    except Exception:
        pass
    return getattr(_TLS, "vid", None) or "local"


def bind(vid):
    """Attach `vid` to the current thread (call at the start of a worker)."""
    _TLS.vid = vid


def record(where, exc=None, message=None, vid=None):
    """Store one error. `exc` may be an exception (its traceback is kept) or
    None with a plain `message`. Never raises."""
    try:
        vid = vid or current_vid()
        if isinstance(exc, BaseException):
            etype = type(exc).__name__
            msg = message or str(exc)
            tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        else:
            etype = "Error"
            msg = message or (str(exc) if exc is not None else "")
            tb = ""
        entry = {"t": time.time(), "where": str(where)[:120], "type": etype,
                 "message": msg[:2000], "traceback": tb[-6000:]}
        print(f"[error-log] {entry['where']}: {etype}: {msg[:300]}", flush=True)
        with _LOCK:
            q = _STORE.pop(vid, None) or deque(maxlen=MAX_PER_VISITOR)
            # The same error reported twice in a row (e.g. by a handler AND
            # by the generic hook) is stored once.
            if not (q and q[-1]["type"] == etype and q[-1]["message"] == entry["message"]
                    and entry["t"] - q[-1]["t"] < 2):
                q.append(entry)
            _STORE[vid] = q
            while len(_STORE) > MAX_VISITORS:
                _STORE.popitem(last=False)
    except Exception:
        pass


def get(vid=None):
    """Errors for this visitor, newest first."""
    with _LOCK:
        return list(reversed(_STORE.get(vid or current_vid(), ())))


def clear(vid=None):
    with _LOCK:
        _STORE.pop(vid or current_vid(), None)


def _where_from_request():
    """Best-effort label for an unhandled Dash callback error."""
    try:
        from flask import request
        body = request.get_json(silent=True) or {}
        out = body.get("output") or ""
        trig = ", ".join(c.get("prop_id", "") for c in (body.get("changedPropIds") and
                         [{"prop_id": p} for p in body["changedPropIds"]] or []))
        return f"Callback {out[:80]}" + (f" (trigger: {trig[:60]})" if trig else "")
    except Exception:
        return "Callback"


def install(server):
    """Record every unhandled exception raised while serving a request
    (Dash callbacks included). Call once with the Flask server."""
    try:
        from flask import got_request_exception

        def _on_exc(sender, exception, **extra):
            try:
                from dash.exceptions import PreventUpdate
                if isinstance(exception, PreventUpdate):
                    return
            except Exception:
                pass
            # Put the class name in the usage log's `err` field, so the admin
            # error table shows what a 5xx crash was (e.g. KeyError).
            try:
                from flask import g
                if not getattr(g, "_usage_err", None):
                    g._usage_err = type(exception).__name__
            except Exception:
                pass
            record(_where_from_request(), exception)

        got_request_exception.connect(_on_exc, server, weak=False)
    except Exception as e:
        print(f"[error-log] install failed: {e}", flush=True)
