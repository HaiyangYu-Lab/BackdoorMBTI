from importlib import import_module


_ATTACKS = {
    "TBT": (".tbt", "TBT"),
}

__all__ = list(_ATTACKS)


def __getattr__(name):
    try:
        module_name, class_name = _ATTACKS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    module = import_module(module_name, __name__)
    attack = getattr(module, class_name)
    globals()[name] = attack
    return attack
