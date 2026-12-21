"""Background LLM calls with a quiet progress line, elapsed time and a Stop button.

Used by both demos on the PV image page (pages/pv_image.py and
page_supporting_files/pv_el_localization.py). A click starts a worker thread
that streams the model's reply; a dcc.Interval polls the job once a second and
updates a one-line status ("Waiting for … · 12 s  Stop  Details"). The Details
fold-out is a timestamped log of every step, including the full error.

Job state lives in diskcache when PVPRO_DISKCACHE_DIR is set (shared by all
gunicorn workers on the host, same switch as PVPRO in pages/pvcopilot.py),
otherwise in this process only.
"""
import base64
import json
import os
import threading
import time
import traceback
import uuid

import dash
from dash import dcc, html, Input, Output, State

REQUEST_TIMEOUT_S = 120     # max wait between two streamed chunks
HARD_LIMIT_S = 240          # whole job; the worker gives up after this
TERMINAL = ('done', 'error', 'cancelled')

_JOBS = {}
_CANCELLED = set()
_STREAMS = {}               # job id -> open stream (only in the worker that runs it)
_LOCK = threading.Lock()
_CACHE = None
JOB_STORE_KIND = 'in-memory (single worker)'
_cache_dir = os.environ.get('PVPRO_DISKCACHE_DIR')
if _cache_dir:
    try:
        import diskcache as _diskcache
        _CACHE = _diskcache.Cache(os.path.join(_cache_dir, 'llm_jobs'))
        _CACHE.set('__probe__', 1, expire=60)
        JOB_STORE_KIND = f'diskcache ({_cache_dir}/llm_jobs)'
    except Exception as _e:   # fall back to memory, and say why in every job log
        _CACHE = None
        JOB_STORE_KIND = f'in-memory (diskcache unavailable: {type(_e).__name__}: {_e})'


# -----------------------------------------------------------------------------
# Job store
# -----------------------------------------------------------------------------
def job_get(jid):
    if not jid:
        return None
    if _CACHE is not None:
        return _CACHE.get('job:' + jid)
    with _LOCK:
        job = _JOBS.get(jid)
        return json.loads(json.dumps(job)) if job else None


def job_put(jid, job):
    job['updated'] = time.time()
    if _CACHE is not None:
        _CACHE.set('job:' + jid, job, expire=3600)
        return
    with _LOCK:
        _JOBS[jid] = json.loads(json.dumps(job))
        for k in list(_JOBS)[:-50]:
            _JOBS.pop(k, None)


def cancel(jid):
    if not jid:
        return
    if _CACHE is not None:
        _CACHE.set('cancel:' + jid, 1, expire=3600)
    with _LOCK:
        _CANCELLED.add(jid)
        stream = _STREAMS.pop(jid, None)
    if stream is not None:      # unblocks the worker if it runs in this process
        try:
            stream.close()
        except Exception:
            pass


def is_cancelled(jid):
    with _LOCK:
        if jid in _CANCELLED:
            return True
    return _CACHE is not None and bool(_CACHE.get('cancel:' + jid))


class _Stopped(Exception):
    pass


def friendly_error(e, fast_model_hint='Gemini 2.5 Flash'):
    """(title, one-line message) for the error card and the progress line."""
    import openai
    status = getattr(e, 'status_code', None)
    text = str(e).lower()
    if isinstance(e, json.JSONDecodeError) and 'cut off' in text:
        return ('Reply was cut off',
                'The model hit its token limit before finishing the answer. Run it again or try another model.')
    if isinstance(e, json.JSONDecodeError):
        return ('Could not read the model output',
                'The reply was not valid JSON. Run it again or try another model.')
    if isinstance(e, openai.AuthenticationError) or status == 401 or 'api_key' in text \
            or 'api key' in text:
        return 'API key problem', 'The OpenRouter API key is missing or invalid on this server.'
    if status == 402 or 'credit' in text:
        return 'Out of credits', 'The OpenRouter account has no credits left for this request.'
    if isinstance(e, openai.RateLimitError) or status == 429 or 'rate limit' in text:
        return 'Rate limit reached', 'Too many requests right now. Wait a moment and try again.'
    if isinstance(e, openai.NotFoundError) or status == 404 or 'no endpoints' in text:
        return ('Model not available',
                'This model is not available on OpenRouter right now. Try another one.')
    if isinstance(e, (openai.APITimeoutError, TimeoutError)) or 'timed out' in text:
        return ('Timed out',
                f'The model took too long to answer. Try again or pick a faster model ({fast_model_hint}).')
    if isinstance(e, openai.APIConnectionError):
        return 'Connection problem', 'The server could not reach OpenRouter. Try again.'
    if 'image/png' in text and 'image/jpeg' in text:
        return 'Image format problem', 'The model is strict about the image format. Re-save the file as JPEG.'
    if isinstance(e, openai.BadRequestError) or status == 400:
        return 'Request rejected', 'The provider rejected the request (see Details).'
    if status and status >= 500:
        return 'Provider error', 'The model provider returned a server error. Try again in a moment.'
    if isinstance(e, ValueError) and 'empty reply' in text:
        return 'Empty reply', 'The model returned nothing. Run it again or try another model.'
    return 'Run failed', f'{type(e).__name__}: {str(e)[:160]}'


def parse_json_reply(text):
    """JSON object from a model reply (code fences and stray prose removed)."""
    text = (text or '').strip()
    if text.startswith('```'):
        text = text.strip('`')
        if text.lower().startswith('json'):
            text = text[4:].strip()
    if '{' in text and '}' in text:
        text = text[text.index('{'): text.rindex('}') + 1]
    return json.loads(text)


# -----------------------------------------------------------------------------
# Worker thread
# -----------------------------------------------------------------------------
def _run_job(jid, client, req):
    """Stream the reply, keep the job record up to date, then post-process it.

    req: model, prompt, data_uri, image_label, max_tokens, postprocess, count_key.
    postprocess(text, finish_reason) -> (json-able result, [log lines], done_text).
    """
    t0 = time.time()
    job = job_get(jid) or {}
    last_push = [0.0]

    def log(msg):
        job.setdefault('log', []).append([round(time.time() - t0, 1), msg])

    def push(force=True, **kw):
        if is_cancelled(jid):
            raise _Stopped()
        job.update(kw)
        if force or time.time() - last_push[0] > 0.4:
            job_put(jid, job)
            last_push[0] = time.time()

    try:
        if not getattr(client, 'api_key', None):
            raise RuntimeError('OPENROUTER_API_KEY is not set on this server.')
        uri = req['data_uri']
        kb = len(uri.split(',', 1)[-1]) * 3 // 4 // 1024
        log(f'Sending {req.get("image_label", "the image")} ({kb} kB) to {req["model"]}')
        push(phase='sending')
        stream = client.chat.completions.create(
            model=req['model'],
            messages=[{'role': 'user', 'content': [
                {'type': 'text', 'text': req['prompt']},
                {'type': 'image_url', 'image_url': {'url': uri}},
            ]}],
            max_tokens=req.get('max_tokens', 4000),
            timeout=REQUEST_TIMEOUT_S,
            stream=True,
            stream_options={'include_usage': True},
        )
        with _LOCK:
            _STREAMS[jid] = stream
        log('Request accepted, waiting for the model')
        push(phase='waiting')

        parts, n_reason, finish, usage = [], 0, None, None
        t_first = t_reason = None
        count_key = req.get('count_key')
        for chunk in stream:
            if time.time() - t0 > HARD_LIMIT_S:
                raise TimeoutError(f'No complete answer after {HARD_LIMIT_S} s')
            extra = getattr(chunk, 'model_extra', None) or {}
            if extra.get('error'):
                raise RuntimeError(f"Provider error during streaming: {extra['error']}")
            if getattr(chunk, 'usage', None):
                usage = chunk.usage
            if not chunk.choices:
                continue
            ch = chunk.choices[0]
            d = ch.delta
            if d is not None:
                reason = getattr(d, 'reasoning', None) or \
                    (getattr(d, 'model_extra', None) or {}).get('reasoning')
                if reason:
                    n_reason += len(reason)
                    if t_reason is None:
                        t_reason = time.time() - t0
                        log('Reasoning started')
                    push(False, phase='thinking', reasoning_chars=n_reason)
                if d.content:
                    if t_first is None:
                        t_first = time.time() - t0
                        log('First output token')
                    parts.append(d.content)
                    text = ''.join(parts)
                    push(False, phase='receiving', chars=len(text),
                         items_so_far=text.count(count_key) if count_key else None)
            if ch.finish_reason:
                finish = ch.finish_reason
        with _LOCK:
            _STREAMS.pop(jid, None)
        if is_cancelled(jid):
            raise _Stopped()

        out = ''.join(parts)
        gen = time.time() - t0 - (t_first or 0)
        msg = 'Answer complete'
        if usage is not None:
            ct = getattr(usage, 'completion_tokens', None)
            msg += f' · {getattr(usage, "prompt_tokens", "?")} in / {ct} out tokens'
            det = getattr(usage, 'completion_tokens_details', None)
            rt = getattr(det, 'reasoning_tokens', None) if det is not None else None
            if rt:
                msg += f' ({rt} reasoning)'
            if ct and gen > 0:
                msg += f' · {ct / gen:.0f} tokens/s'
        else:
            msg += f' · {len(out)} characters'
        if finish not in (None, 'stop'):
            msg += f' · stop reason: {finish}'
        log(msg)
        if not out.strip():
            raise ValueError('The model returned an empty reply.')
        if finish == 'length':
            log(f'Warning: hit the {req.get("max_tokens", 4000)}-token limit, the answer may be cut off')
        push(phase='parsing', raw=out[:20000])
        try:
            result, lines, done_text = req['postprocess'](out, finish)
        except json.JSONDecodeError as e:
            if finish == 'length':
                raise json.JSONDecodeError(f'reply cut off at the token limit: {e.msg}', e.doc, e.pos)
            raise
        for line in lines:
            log(line)
        push(phase='done', result=result, done_text=done_text, finished=time.time())
    except _Stopped:
        log('Stopped by the user')
        job.update(phase='cancelled', finished=time.time())
        job_put(jid, job)
    except Exception as e:
        with _LOCK:
            _STREAMS.pop(jid, None)
        if is_cancelled(jid):
            log('Stopped by the user')
            job.update(phase='cancelled', finished=time.time())
        else:
            title, msg = friendly_error(e, req.get('fast_model_hint', 'Gemini 2.5 Flash'))
            log(f'Error: {type(e).__name__}: {str(e)[:200]}')
            job.update(phase='error', error_title=title, error_msg=msg,
                       error_detail=traceback.format_exc()[-4000:], finished=time.time())
        job_put(jid, job)


def start_job(client, req, extra=None):
    """Create a job record and start its worker thread; returns the job id and record."""
    jid = uuid.uuid4().hex
    job = {'phase': 'starting', 'model': req['model'],
           'model_name': req.get('model_name', req['model']),
           'count_label': req.get('count_label'), 'started': time.time(),
           'log': [[0.0, f'Started · job {jid[:8]} · worker {os.getpid()} · {JOB_STORE_KIND} job store']]}
    job.update(extra or {})
    job_put(jid, job)
    threading.Thread(target=_run_job, args=(jid, client, req), daemon=True).start()
    return jid, job


# -----------------------------------------------------------------------------
# Progress line
# -----------------------------------------------------------------------------
def _fmt_s(s):
    s = max(0.0, s)
    return f'{s:.0f} s' if s < 60 else f'{int(s // 60)}:{int(s % 60):02d} min'


def log_text(job, jid=None):
    """Plain-text log, for the technical details of an error card."""
    if job is None:
        return (f'Job {jid} not found on worker pid {os.getpid()} (job store: {JOB_STORE_KIND}).\n'
                'With several gunicorn workers, set PVPRO_DISKCACHE_DIR so they share job state.')
    lines = [f'{t:6.1f} s  {m}' for t, m in job.get('log', [])]
    if job.get('error_detail'):
        lines += ['', job['error_detail']]
    return '\n'.join(lines)


def _log_view(rows, detail=None):
    """Two-column log: time | event; an error traceback folds out underneath."""
    out = [html.Div([html.Span(t, className='pv-job-t'), html.Span(m, className='pv-job-m')],
                    className='pv-job-logrow' + (' pv-job-logrow-warn' if m.startswith(('Warning', 'Error'))
                                                  else ''))
           for t, m in rows]
    if detail:
        out.append(html.Details([html.Summary('Technical details'),
                                 html.Pre(detail, className='pv-job-trace')],
                                className='pv-job-tracebox'))
    return out


def progress_view(job, jid=None):
    """(className, text, elapsed, stop-button style, log) for the progress box."""
    now = time.time()
    if job is None:
        return ('pv-job-progress pv-job-error',
                'Lost track of this run — the server may have restarted', '',
                {'display': 'none'},
                _log_view([('—', f'Job {jid} not found on worker {os.getpid()} '
                                 f'({JOB_STORE_KIND} job store). With several gunicorn workers, '
                                 'set PVPRO_DISKCACHE_DIR so they share job state.')]))
    phase = job.get('phase', 'starting')
    name = job.get('model_name') or job.get('model', 'the model')
    started = job.get('started', now)
    if phase not in TERMINAL and now - started > HARD_LIMIT_S + 30:
        phase = 'stale'
    running = phase not in TERMINAL and phase != 'stale'
    if job.get('count_label') and job.get('items_so_far') is not None:
        receiving = f'Receiving {job["count_label"]} — {job["items_so_far"]} so far'
    else:
        receiving = f'Receiving the answer — {job.get("chars", 0)} characters'
    text = {
        'starting': 'Starting',
        'sending': f'Sending the image to {name}',
        'waiting': f'Waiting for {name}',
        'thinking': f'{name} is thinking',
        'receiving': receiving,
        'parsing': 'Reading the answer',
        'done': 'Done',
        'error': f'Failed — {job.get("error_title", "error")}',
        'cancelled': 'Stopped',
        'stale': 'No answer from the background job',
    }.get(phase, phase)
    if running:
        elapsed = html.Span(_fmt_s(now - started), className='pv-job-elapsed',
                            **{'data-elapsed': f'{now - started:.2f}'})
    else:
        took = job.get('finished', now) - started
        elapsed = html.Span(f'in {took:.1f} s' if phase == 'done' else f'after {_fmt_s(took)}',
                            className='pv-job-elapsed-final')
    rows = [(f'{t:.1f} s', m) for t, m in job.get('log', [])]
    if phase == 'stale':
        rows.append(('—', f'No update for {now - job.get("updated", started):.0f} s; the worker '
                          'probably stopped (server restart or crash). Run it again.'))
    detail = job.get('error_detail') if phase == 'error' else None
    state = {'done': 'done', 'error': 'error', 'stale': 'error',
             'cancelled': 'stopped'}.get(phase, 'running')
    return (f'pv-job-progress pv-job-{state}', text, elapsed,
            {} if running else {'display': 'none'}, _log_view(rows, detail))


def progress_panel(prefix):
    """Static layout for one progress box (+ its job store and poll interval)."""
    return html.Div([
        html.Div([
            html.Div([
                html.Span(className='pv-job-dot'),
                html.Span(id=f'{prefix}-prog-text', className='pv-job-text'),
                html.Span(id=f'{prefix}-prog-elapsed'),
                html.Button('Stop', id=f'{prefix}-stop-btn', n_clicks=0,
                            className='pv-job-stop', style={'display': 'none'}),
            ], className='pv-job-row'),
            html.Details([
                html.Summary('Details'),
                html.Div(id=f'{prefix}-prog-log', className='pv-job-log'),
            ], className='pv-job-details'),
        ], id=f'{prefix}-progress', className='pv-job-progress pv-job-hidden'),
        dcc.Store(id=f'{prefix}-job'),
        dcc.Interval(id=f'{prefix}-poll', interval=1000, disabled=True),
    ])


def register_job_ui(app, *, prefix, client, run_input, states, make_request,
                    render_done, warning_card, result_id, reset_inputs=()):
    """Wire start / poll / stop / reset for one progress panel.

    make_request(*state_values) -> request dict for _run_job, or a component to
    show instead (e.g. "pick an image first"). render_done(job) -> result view.
    """
    hidden = ('pv-job-progress pv-job-hidden', '', '', {'display': 'none'}, [])

    def prog_outputs(dup):
        return [Output(f'{prefix}-progress', 'className', allow_duplicate=dup),
                Output(f'{prefix}-prog-text', 'children', allow_duplicate=dup),
                Output(f'{prefix}-prog-elapsed', 'children', allow_duplicate=dup),
                Output(f'{prefix}-stop-btn', 'style', allow_duplicate=dup),
                Output(f'{prefix}-prog-log', 'children', allow_duplicate=dup)]

    if reset_inputs:
        @app.callback(
            prog_outputs(True) + [Output(f'{prefix}-poll', 'disabled', allow_duplicate=True)],
            list(reset_inputs),
            State(f'{prefix}-job', 'data'),
            prevent_initial_call=True,
        )
        def _reset(*args):
            jobref = args[-1]
            if jobref and jobref.get('id'):
                cancel(jobref['id'])
            return list(hidden) + [True]

    @app.callback(
        [Output(f'{prefix}-job', 'data'),
         Output(f'{prefix}-poll', 'disabled', allow_duplicate=True),
         Output(result_id, 'children', allow_duplicate=True)] + prog_outputs(True),
        run_input,
        list(states) + [State(f'{prefix}-job', 'data')],
        prevent_initial_call=True,
    )
    def _start(n_clicks, *args):
        if not n_clicks:
            return [dash.no_update] * 8
        *vals, jobref = args
        req = make_request(*vals)
        if not isinstance(req, dict):          # nothing to run: show the message
            return [dash.no_update, True, req] + list(hidden)
        if jobref and jobref.get('id'):
            cancel(jobref['id'])               # a new run replaces the old one
        jid, job = start_job(client, req, req.get('job_extra'))
        return [{'id': jid}, False, ''] + list(progress_view(job, jid))

    @app.callback(
        prog_outputs(False) + [Output(result_id, 'children', allow_duplicate=True),
                               Output(f'{prefix}-poll', 'disabled')],
        Input(f'{prefix}-poll', 'n_intervals'),
        State(f'{prefix}-job', 'data'),
        prevent_initial_call=True,
    )
    def _poll(_, jobref):
        jid = (jobref or {}).get('id')
        job = job_get(jid)
        if job is not None and is_cancelled(jid) and job.get('phase') not in TERMINAL:
            job['phase'] = 'cancelled'
            job.setdefault('finished', time.time())
        view = list(progress_view(job, jid))
        if job is None or view[1] == 'No answer from the background job':
            return view + [warning_card('Lost track of this run.',
                                        'The background job is gone or stopped responding. '
                                        'Run it again.', log_text(job, jid)), True]
        phase = job.get('phase')
        if phase == 'done':
            try:
                result = render_done(job)
            except Exception as e:
                result = warning_card('Could not show the result.', f'{type(e).__name__}: {e}',
                                      traceback.format_exc()[-3000:])
            return view + [result, True]
        if phase == 'error':
            return view + [warning_card(job.get('error_title', 'Run failed') + '.',
                                        job.get('error_msg', ''), log_text(job, jid)), True]
        if phase == 'cancelled':
            return view + ['', True]
        return view + [dash.no_update, False]

    @app.callback(
        prog_outputs(True) + [Output(f'{prefix}-poll', 'disabled', allow_duplicate=True),
                              Output(result_id, 'children', allow_duplicate=True)],
        Input(f'{prefix}-stop-btn', 'n_clicks'),
        State(f'{prefix}-job', 'data'),
        prevent_initial_call=True,
    )
    def _stop(n_clicks, jobref):
        jid = (jobref or {}).get('id')
        if not n_clicks or not jid:
            return [dash.no_update] * 7
        cancel(jid)
        job = job_get(jid) or {}
        if job.get('phase') in ('done', 'error'):
            return [dash.no_update] * 7
        job.setdefault('log', []).append(
            [round(time.time() - job.get('started', time.time()), 1), 'Stop requested'])
        job.update(phase='cancelled', finished=time.time())
        return list(progress_view(job, jid)) + [True, '']
