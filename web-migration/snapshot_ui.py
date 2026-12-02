"""Build-time interface for page declarations exported to the React site."""

from functools import lru_cache, wraps
import pickle
from types import SimpleNamespace


def cache_data(function=None, *, max_entries=128, **_):
    def decorate(target):
        @lru_cache(maxsize=max_entries)
        def read(key):
            args, kwargs = pickle.loads(key)
            return pickle.dumps(target(*args, **kwargs))

        @wraps(target)
        def wrapped(*args, **kwargs):
            return pickle.loads(read(pickle.dumps((args, kwargs))))

        wrapped.clear = read.cache_clear
        return wrapped

    return decorate if function is None else decorate(function)


def cache_resource(function=None, *, max_entries=128, **_):
    def decorate(target):
        wrapped = lru_cache(maxsize=max_entries)(target)
        wrapped.clear = wrapped.cache_clear
        return wrapped

    return decorate if function is None else decorate(function)


def column(kind):
    def configure(label=None, *, width=None, help=None, pinned=None, **options):
        return {
            "label": label, "width": width, "help": help, "pinned": pinned,
            "type_config": {"type": kind, **options},
        }
    return configure


column_config = SimpleNamespace(
    TextColumn=column("text"), NumberColumn=column("number"), DateColumn=column("date"),
    ProgressColumn=column("progress"), LinkColumn=column("link"),
)
