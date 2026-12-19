import inspect

from src.tools import default_registry, registry

print("== public names in registry.py ==")
for name, obj in inspect.getmembers(registry):
    if name.startswith("_") or getattr(obj, "__module__", None) != registry.__name__:
        continue
    if inspect.isclass(obj):
        print(f"class {name}{inspect.signature(obj)}")
        for mname, m in inspect.getmembers(obj, inspect.isfunction):
            if not mname.startswith("_"):
                print(f"    .{mname}{inspect.signature(m)}")
    elif inspect.isfunction(obj):
        print(f"def {name}{inspect.signature(obj)}")

print("\n== default_registry ==", type(default_registry).__name__)
for label, call in [
    ("export_schemas sample", lambda: default_registry.export_schemas(["list_active_strategies"])),
    ("execute sample", lambda: default_registry.execute("list_active_strategies", {})),
]:
    try:
        out = call()
        print(f"\n{label}: type={type(out).__name__}")
        print(str(out)[:700])
    except Exception as exc:  # names may differ; the error tells me what to adapt
        print(f"\n{label}: FAILED -> {type(exc).__name__}: {exc}")