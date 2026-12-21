"""Which LLM a visitor picked for column mapping + AI diagnosis.

The page's "GPT / Opus" toggle writes the choice here (per browser, keyed like
utils.error_log); analysis_utils.active_llm() reads it. Default: "gpt".
Kept in memory; the browser re-sends its saved choice on every page load.
"""
import threading

from utils import error_log

VALID = ("gpt", "opus")
DEFAULT = "gpt"
_LOCK = threading.Lock()
_CHOICE = {}


def set_choice(choice, vid=None):
    choice = choice if choice in VALID else DEFAULT
    with _LOCK:
        _CHOICE[vid or error_log.current_vid()] = choice
        if len(_CHOICE) > 5000:           # crude bound
            _CHOICE.pop(next(iter(_CHOICE)))
    return choice


def get_choice(vid=None):
    with _LOCK:
        return _CHOICE.get(vid or error_log.current_vid(), DEFAULT)
