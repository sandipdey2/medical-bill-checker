"""Guard against Streamlit Cloud running stale in-memory modules after a git pull."""

import ast
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "app.py"


def _load_guard():
    tree = ast.parse(APP.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_purge_stale_billcheck_modules")
    ns = {"Path": Path, "__file__": str(APP)}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(APP), "exec"), ns)
    return ns["_purge_stale_billcheck_modules"]


def test_guard_purges_billcheck_modules_when_fingerprint_changes():
    import billcheck.classifier  # noqa: F401

    guard = _load_guard()
    saved = getattr(sys, "_billcheck_code_fingerprint", None)
    saved_modules = {k: v for k, v in sys.modules.items() if k == "billcheck" or k.startswith("billcheck.")}
    try:
        sys._billcheck_code_fingerprint = None
        guard()  # loaded before any fingerprint (older app.py): purge
        assert "billcheck.classifier" not in sys.modules
        import billcheck.classifier  # noqa: F401,F811

        guard()  # unchanged files: keep modules
        assert "billcheck.classifier" in sys.modules
        sys._billcheck_code_fingerprint = "stale"
        guard()  # changed files: purge so the next import is fresh
        assert "billcheck.classifier" not in sys.modules
    finally:
        # Restore the original module objects so other tests' monkeypatches still apply.
        sys.modules.update(saved_modules)
        if saved is None:
            if hasattr(sys, "_billcheck_code_fingerprint"):
                del sys._billcheck_code_fingerprint
        else:
            sys._billcheck_code_fingerprint = saved
