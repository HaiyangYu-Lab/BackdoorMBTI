from importlib import import_module


_ATTACKS = {
    "Badnet": (".badnet", "Badnet"),
    "BadNet": (".badnet", "Badnet"),
    "Blend": (".blend", "Blend"),
    "Bpp": (".bpp", "Bpp"),
    "LabelConsistent": (".label_consistent", "LabelConsistent"),
    "LowFrequency": (".low_frequency", "LowFrequency"),
    "Refool": (".refool", "Refool"),
    "Sig": (".sig", "Sig"),
    "Ssba": (".ssba", "Ssba"),
    "Wanet": (".wanet", "Wanet"),
    "Imc": (".imc", "Imc"),
    "Trojan": (".trojan", "Trojan"),
    "AdaptiveBlend": (".adaptive_blend", "AdaptiveBlend"),
    "DynaTrigger": (".dyna_trigger", "DynaTrigger"),
    "Iad": (".iad", "Iad"),
    "PnoiseAttack": (".pnoise_attack", "PnoiseAttack"),
    "Sbat": (".sbat", "Sbat"),
    "Embtrojan": (".embtrojan", "Embtrojan"),
    "Ubw": (".ubw", "Ubw"),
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
