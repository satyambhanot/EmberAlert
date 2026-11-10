"""Find every model specification without importing the model modules by name.

Each module in ``src/models/`` defines ``get_specs() -> list[ModelSpec]``. :func:`discover_specs` imports every
module of the package, collects those specs and validates them, so adding a model means adding a file, never editing
the evaluation code (open/closed principle).

Typical use::

    from src.registry import discover_specs
    specs = discover_specs()  # baselines first, then linear, then non-linear, each family sorted by name
"""

import importlib
import pkgutil

from src.contracts import FAMILIES, validate_spec


def discover_specs(package="src.models"):
    """Collect and validate the model specifications of every module in ``package``.

    Modules without a ``get_specs`` function are skipped silently.

    Args:
        package: Dotted name of the package whose modules are searched.

    Returns:
        List of ``ModelSpec`` sorted by family (baseline, linear, non-linear) and then by name.

    Raises:
        ValueError: If two specs share a name (``"Duplicate model name: <name>"``) or a spec breaks the contract.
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
