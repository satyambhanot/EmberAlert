"""Find every model spec without importing the model modules by name.

Each module in ``src/models/`` defines ``get_specs()``. ``discover_specs`` imports them all, so adding a model means
adding a file, not editing the evaluation code.
"""

import importlib
import pkgutil

from src.contracts import FAMILIES, validate_spec


def discover_specs(package="src.models"):
    """All validated specs of the modules in ``package``, sorted by family (baseline, linear, non-linear) then name.

    Modules without ``get_specs`` are skipped. Raises ``ValueError`` on a duplicate name or a spec that breaks the
    contract.
    """
    root = importlib.import_module(package)
    specs = {}
    for module_info in pkgutil.iter_modules(root.__path__):
        module = importlib.import_module(f"{package}.{module_info.name}")
        get_specs = getattr(module, "get_specs", None)
        if get_specs is None:
            continue
        for spec in get_specs():
            validate_spec(spec)
            if spec.name in specs:
                raise ValueError(f"Duplicate model name: {spec.name}")
            specs[spec.name] = spec
    return sorted(specs.values(), key=lambda spec: (FAMILIES.index(spec.family), spec.name))
