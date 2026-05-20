from __future__ import annotations

import ast
import fnmatch
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "viewer" / "mwir_ship_signature_viewer.py"

SOFTWARE_TEST_FILES = [
    ROOT / "software_test" / "model.nas",
    ROOT / "software_test" / "sea_surface_wideY_narrowX_waves_with_wake_minusX.nas",
    ROOT / "software_test" / "Tem" / "result_modify_pid7_9_10_shipdriven_v2.csv",
    ROOT / "software_test" / "Leave" / "leave_radiance_3_5um_RSR_timevarying_spectral_pid7_9_10_shipdriven_v3.csv",
    ROOT / "software_test" / "Sensor" / "sensor_radiance_3_5um_RSR_timevarying_spectral_pid7_9_10_shipdriven_v3.csv",
]

FORBIDDEN_STRATEGY_PATTERNS = [
    "spray_after_surface_temperature_estimate_*.csv",
    "spray_after_surface_temperature_static_*.csv",
    "leave_radiance_3_5um_RSR_timevarying_spectral_adaptive_*.csv",
    "sensor_radiance_3_5um_RSR_timevarying_spectral_adaptive_*.csv",
    "leave_radiance_3_5um_RSR_timevarying_spectral_static_*.csv",
    "sensor_radiance_3_5um_RSR_timevarying_spectral_static_*.csv",
    "atmos_timevarying_spectral_3_5um_param_regen_fog_on_adaptive_*.csv",
    "atmos_timevarying_spectral_3_5um_param_regen_fog_on_adaptive_*.json",
    "atmos_timevarying_spectral_3_5um_param_regen_fog_on_static_*.csv",
    "atmos_timevarying_spectral_3_5um_param_regen_fog_on_static_*.json",
    "fog_inferred_dsd_adaptive_*.csv",
    "fog_inferred_dsd_static_*.csv",
    "fog_on_atmos_optical_depth_diagnostics_*.csv",
]


def report(status: str, message: str) -> None:
    print(f"[{status}] {message}")


def compile_source() -> bool:
    try:
        source = MODULE_PATH.read_text(encoding="utf-8")
        compile(source, str(MODULE_PATH), "exec")
    except Exception as exc:
        report("FAIL", f"syntax compilation failed: {type(exc).__name__}: {exc}")
        return False
    report("OK", "syntax compilation passed")
    return True


def _is_name_main_test(node: ast.AST) -> bool:
    if not isinstance(node, ast.Compare):
        return False
    if not isinstance(node.left, ast.Name) or node.left.id != "__name__":
        return False
    if len(node.ops) != 1 or not isinstance(node.ops[0], ast.Eq):
        return False
    if len(node.comparators) != 1:
        return False
    comp = node.comparators[0]
    return isinstance(comp, ast.Constant) and comp.value == "__main__"


def _is_app_run_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    return (
        isinstance(func, ast.Attribute)
        and func.attr in {"run", "run_server"}
        and isinstance(func.value, ast.Name)
        and func.value.id == "app"
    )


def check_entry_point_guard() -> bool:
    try:
        tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"), filename=str(MODULE_PATH))
    except Exception as exc:
        report("FAIL", f"AST parse failed: {type(exc).__name__}: {exc}")
        return False

    guarded_runs = set()
    all_runs = set()
    for node in ast.walk(tree):
        if _is_app_run_call(node):
            all_runs.add((node.lineno, node.col_offset))
        if isinstance(node, ast.If) and _is_name_main_test(node.test):
            for child in ast.walk(node):
                if _is_app_run_call(child):
                    guarded_runs.add((child.lineno, child.col_offset))

    if not all_runs:
        report("FAIL", "no app.run/app.run_server call found")
        return False
    if all_runs != guarded_runs:
        report("FAIL", "one or more Dash server launch calls are outside the __main__ guard")
        return False
    report("OK", "Dash server launch is protected by the __main__ guard")
    return True


def check_software_test_dataset() -> bool:
    missing = [str(path.relative_to(ROOT)) for path in SOFTWARE_TEST_FILES if not path.exists()]
    if missing:
        report("FAIL", "software_test dataset is incomplete: " + ", ".join(missing))
        return False
    report("OK", "software_test baseline dataset files are present")
    return True


def check_forbidden_strategy_files() -> bool:
    hits = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        name = path.name
        for pattern in FORBIDDEN_STRATEGY_PATTERNS:
            if fnmatch.fnmatchcase(name, pattern):
                hits.append(str(path.relative_to(ROOT)))
                break
    if hits:
        report("FAIL", "forbidden adaptive/static strategy files remain: " + ", ".join(sorted(hits)))
        return False
    report("OK", "no forbidden adaptive/static strategy files found")
    return True


def attempt_safe_import() -> bool:
    cmd = [
        sys.executable,
        "-c",
        (
            "import importlib.util, pathlib, sys; "
            f"p = pathlib.Path(r'{MODULE_PATH}'); "
            "spec = importlib.util.spec_from_file_location('mwir_ship_signature_viewer', p); "
            "m = importlib.util.module_from_spec(spec); "
            "sys.modules[spec.name] = m; "
            "spec.loader.exec_module(m); "
            "print('IMPORT_OK'); "
            "print(getattr(getattr(m, 'G_DATA', object()), 'v4_builtin_status', ''))"
        ),
    ]
    try:
        result = subprocess.run(
            cmd,
            cwd=str(ROOT),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        report("FAIL", "module import timed out; this may indicate the Dash server launched during import")
        return False

    output = (result.stdout or "") + (result.stderr or "")
    if result.returncode == 0 and "IMPORT_OK" in result.stdout:
        report("OK", "module import completed without launching the Dash server")
        status_lines = [line.strip() for line in result.stdout.splitlines() if line.strip() and line.strip() != "IMPORT_OK"]
        if status_lines:
            report("INFO", f"runtime resource status: {' | '.join(status_lines)}")
        return True

    report("FAIL", "module import failed")
    if output.strip():
        print(output.strip())
    return False


def main() -> int:
    checks = [
        compile_source(),
        check_entry_point_guard(),
        check_software_test_dataset(),
        check_forbidden_strategy_files(),
        attempt_safe_import(),
    ]
    if all(checks):
        report("OK", "smoke test completed")
        return 0
    report("FAIL", "smoke test failed")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
