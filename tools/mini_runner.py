"""Fallback when pytest is unavailable (offline sandboxes). CI uses real pytest."""
import importlib.util
import inspect
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
fail = ok = 0
for f in sorted(Path(__file__).resolve().parents[1].glob("tests/test_*.py")):
    spec = importlib.util.spec_from_file_location(f.stem, f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name, fn in inspect.getmembers(mod, inspect.isfunction):
        if name.startswith("test_"):
            try:
                fn()
                ok += 1
            except Exception:
                fail += 1
                print("FAIL", f.name, name)
                traceback.print_exc()
print(f"{ok} passed, {fail} failed")
sys.exit(1 if fail else 0)
