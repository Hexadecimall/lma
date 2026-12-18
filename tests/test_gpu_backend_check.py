"""Model-free checks that GPU CI cannot report missing devices as passing tests."""

import importlib.util
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "gpu_backend_check", Path(__file__).with_name("gpu_backend_check.py")
)
assert spec is not None and spec.loader is not None
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


class GpuBackendChecks(unittest.TestCase):
    def report(
        self,
        root,
        *,
        skip_normal=False,
        fail_normal=False,
        pass_off=False,
        missing=False,
        duplicate=False,
    ):
        suite = ET.Element("testsuite")
        names = sorted(check.expected_cases())
        if missing:
            names.pop()
        if duplicate:
            names.append(names[0])
        normal = next(name for name in names if not name.endswith("-off"))
        for name in names:
            case = ET.SubElement(suite, "testcase", name=name, status="run")
            if (name.endswith("-off") and not pass_off) or (
                name == normal and skip_normal
            ):
                case.set("status", "notrun")
                ET.SubElement(case, "skipped", message="SKIP_RETURN_CODE=77")
            elif name == normal and fail_normal:
                ET.SubElement(case, "failure", message="numerical mismatch")
        path = Path(root) / "report.xml"
        ET.ElementTree(suite).write(path)
        return path

    def test_valid_report_requires_real_normal_execution(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(check.validate_report(self.report(root)), (15, 15))

    def test_missing_devices_cannot_pass_as_skips(self):
        with (
            tempfile.TemporaryDirectory() as root,
            self.assertRaisesRegex(ValueError, "normal case skipped"),
        ):
            check.validate_report(self.report(root, skip_normal=True))

    def test_failures_missing_duplicate_and_false_fusion_control_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            for options in (
                {"fail_normal": True},
                {"missing": True},
                {"duplicate": True},
                {"pass_off": True},
            ):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    check.validate_report(self.report(root, **options))

    def test_normal_cases_require_ctest_run_status(self):
        with tempfile.TemporaryDirectory() as root:
            for status in ("disabled", "notrun", "", None):
                with self.subTest(status=status):
                    path = self.report(root)
                    tree = ET.parse(path)
                    normal = next(
                        case
                        for case in tree.getroot()
                        if not case.attrib["name"].endswith("-off")
                    )
                    if status is None:
                        del normal.attrib["status"]
                    else:
                        normal.set("status", status)
                    tree.write(path)
                    with self.assertRaisesRegex(
                        ValueError, "normal case did not execute"
                    ):
                        check.validate_report(path)

    def test_off_cases_require_executed_skip_not_missing_or_disabled_tests(self):
        with tempfile.TemporaryDirectory() as root:
            for status, message in (
                ("disabled", "SKIP_RETURN_CODE=77"),
                ("notrun", "Unable to find executable"),
                ("notrun", "Disabled"),
                ("run", "SKIP_RETURN_CODE=77"),
            ):
                with self.subTest(status=status, message=message):
                    path = self.report(root)
                    tree = ET.parse(path)
                    off = next(
                        case
                        for case in tree.getroot()
                        if case.attrib["name"].endswith("-off")
                    )
                    off.set("status", status)
                    skipped = off.find("skipped")
                    assert skipped is not None
                    skipped.set("message", message)
                    tree.write(path)
                    with self.assertRaisesRegex(
                        ValueError, "did not execute and return skip code"
                    ):
                        check.validate_report(path)

    def test_error_elements_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path = self.report(root)
            tree = ET.parse(path)
            ET.SubElement(tree.getroot()[0], "error", message="backend error")
            tree.write(path)
            with self.assertRaisesRegex(ValueError, "conformance failed"):
                check.validate_report(path)

    @unittest.skipUnless(shutil.which("ctest"), "CTest is not installed")
    def test_real_ctest_junit_skip_and_disabled_semantics(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            definitions = []
            for name in sorted(check.expected_cases()):
                code = 77 if name.endswith("-off") else 0
                definitions.append(
                    f'add_test("{name}" "{Path(sys.executable).as_posix()}" '
                    f'-c "raise SystemExit({code})")'
                )
                definitions.append(
                    f'set_tests_properties("{name}" PROPERTIES SKIP_RETURN_CODE 77)'
                )
            normal = "expert-cache-gpu-graph"
            for disabled in (False, True):
                with self.subTest(disabled=disabled):
                    lines = definitions + (
                        [f'set_tests_properties("{normal}" PROPERTIES DISABLED TRUE)']
                        if disabled
                        else []
                    )
                    (directory / "CTestTestfile.cmake").write_text("\n".join(lines))
                    report = directory / "report.xml"
                    subprocess.run(
                        [
                            "ctest",
                            "--test-dir",
                            str(directory),
                            "--no-tests=error",
                            "--output-junit",
                            str(report),
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    if disabled:
                        with self.assertRaisesRegex(
                            ValueError, "normal case did not execute"
                        ):
                            check.validate_report(report)
                    else:
                        self.assertEqual(check.validate_report(report), (15, 15))

    def test_backend_builds_are_explicit_and_no_cpu_substitute_is_selected(self):
        for backend in ("CUDA", "Vulkan"):
            args = check.configure_command(
                backend, Path("dedicated"), "75" if backend == "CUDA" else None
            )
            self.assertIn(f"-DLLAMA_EXPERT_CACHE_GPU_BACKEND={backend}", args)
            self.assertIn("-DBUILD_SHARED_LIBS=OFF", args)
            self.assertIn("-DGGML_METAL=OFF", args)
            self.assertIn(f"-DGGML_CUDA={'ON' if backend == 'CUDA' else 'OFF'}", args)
            self.assertIn(
                f"-DGGML_VULKAN={'ON' if backend == 'Vulkan' else 'OFF'}", args
            )
            self.assertNotIn("AUTO", args)
            if backend == "CUDA":
                self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=75", args)
                self.assertIn("-DGGML_CUDA_GRAPHS=ON", args)

    def test_compile_only_never_runs_ctest_or_claims_runtime_validation(self):
        with patch.object(check, "run") as run:
            self.assertEqual(
                check.main(
                    ["--backend", "Vulkan", "--build-dir", "target/mock-vulkan"]
                ),
                0,
            )
            self.assertEqual(run.call_count, 2)
            self.assertTrue(
                all(call.args[0][0] == "cmake" for call in run.call_args_list)
            )

    def test_runtime_cuda_defaults_to_native_but_respects_explicit_arch(self):
        with tempfile.TemporaryDirectory() as root:
            for arch in (None, "75"):
                with (
                    self.subTest(arch=arch),
                    patch.object(check, "run") as run,
                    patch.object(check, "validate_report", return_value=(15, 15)),
                ):
                    argv = ["--backend", "CUDA", "--build-dir", root, "--runtime"]
                    if arch is not None:
                        argv.extend(["--cuda-arch", arch])
                    self.assertEqual(check.main(argv), 0)
                    self.assertIn(
                        f"-DCMAKE_CUDA_ARCHITECTURES={arch or 'native'}",
                        run.call_args_list[0].args[0],
                    )
        with patch.object(check, "run") as run:
            self.assertEqual(
                check.main(["--backend", "CUDA", "--build-dir", "target/mock-cuda"]), 0
            )
            self.assertFalse(
                any(
                    arg.startswith("-DCMAKE_CUDA_ARCHITECTURES=")
                    for arg in run.call_args_list[0].args[0]
                )
            )

    def test_stale_report_removed_even_when_configure_fails(self):
        with tempfile.TemporaryDirectory() as root:
            report = Path(root) / "gpu-conformance.xml"
            report.write_text("stale successful run")
            with patch.object(check, "run", side_effect=OSError("configure failed")):
                self.assertEqual(
                    check.main(
                        ["--backend", "Vulkan", "--build-dir", root, "--runtime"]
                    ),
                    1,
                )
            self.assertFalse(report.exists())

    def test_runtime_requires_non_skipped_report(self):
        with tempfile.TemporaryDirectory() as root:
            with (
                patch.object(check, "run") as run,
                patch.object(
                    check, "validate_report", return_value=(15, 15)
                ) as validate,
            ):
                self.assertEqual(
                    check.main(
                        [
                            "--backend",
                            "CUDA",
                            "--cuda-arch",
                            "75",
                            "--build-dir",
                            root,
                            "--runtime",
                        ]
                    ),
                    0,
                )
                self.assertEqual(run.call_count, 3)
                self.assertEqual(run.call_args.args[0][0], "ctest")
                validate.assert_called_once_with(
                    Path(root).resolve() / "gpu-conformance.xml"
                )
            with (
                patch.object(check, "run"),
                patch.object(
                    check,
                    "validate_report",
                    side_effect=ValueError("normal case skipped"),
                ),
            ):
                self.assertEqual(
                    check.main(
                        ["--backend", "Vulkan", "--build-dir", root, "--runtime"]
                    ),
                    1,
                )


if __name__ == "__main__":
    unittest.main()
