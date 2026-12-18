#!/usr/bin/env python3
"""Build model-free CUDA/Vulkan expert-cache conformance, optionally execute it.

No GGUFs, downloads, model servers, or CPU backend substitution. --runtime needs
an explicitly available backend device/driver. A Vulkan software ICD is allowed
when deliberately selected by the caller; that is correctness, not GPU speed or
hardware conformance. Unsupported fusion-off cases must skip; normal cases must
actually execute and pass. Compilation alone never claims runtime validation.
"""

import argparse
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "vendor/llama-cpp-sys-2/llama.cpp"


def expected_cases():
    names = set()
    for fusion in ("on", "off"):
        for case in (
            "decode",
            "prefill-last",
            "prefill-all",
            "prefill-empty",
            "prefill-boundary",
            "prefill-fallback",
        ):
            name = f"expert-cache-gpu-graph-{case}-{fusion}"
            if fusion == "on" and case == "decode":
                name = "expert-cache-gpu-graph"
            names.add(name)
        for capacity in ("tile2", "full", "fused-tile2"):
            names.add(f"expert-cache-gpu-graph-{capacity}-{fusion}")
        for capacity in ("tile2", "tile3", "full", "fused-tile2"):
            names.add(f"expert-cache-gpu-graph-stress-{capacity}-{fusion}")
        for case in ("prefill-fallback", "prefill-empty"):
            names.add(f"expert-cache-gpu-graph-fused-{case}-{fusion}")
    return names


def validate_report(path):
    cases = list(ET.parse(path).getroot().iter("testcase"))
    names = [case.get("name") for case in cases]
    if len(names) != len(set(names)) or set(names) != expected_cases():
        raise ValueError(
            "expected the exact 30-case native GPU matrix, without missing/duplicate cases"
        )
    passed = skipped = 0
    for case in cases:
        name = case.attrib["name"]
        if case.find("failure") is not None or case.find("error") is not None:
            raise ValueError(f"native backend conformance failed: {name}")
        skip = case.find("skipped")
        is_skipped = skip is not None
        status = case.get("status")
        if name.endswith("-off"):
            if not is_skipped:
                raise ValueError(
                    f"CUDA/Vulkan must not claim unsupported Metal fusion-off control: {name}"
                )
            if status != "notrun" or skip.get("message") != "SKIP_RETURN_CODE=77":
                raise ValueError(
                    f"unsupported case did not execute and return skip code 77: {name}"
                )
            skipped += 1
        else:
            if is_skipped:
                raise ValueError(
                    f"normal case skipped: {name}; backend device/runtime coverage is missing"
                )
            # CTest emits disabled cases without a failure or skipped element.
            if status != "run":
                raise ValueError(
                    f"normal case did not execute (status={status!r}): {name}"
                )
            passed += 1
    if (passed, skipped) != (15, 15):
        raise ValueError(
            "expected 15 executed normal cases and 15 explicitly unsupported fusion-off cases"
        )
    return passed, skipped


def configure_command(backend, directory, arch=None):
    args = [
        "cmake",
        "-S",
        str(SOURCE),
        "-B",
        str(directory),
        "-G",
        "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_SHARED_LIBS=OFF",
        "-DGGML_NATIVE=OFF",
        "-DGGML_METAL=OFF",
        "-DGGML_BLAS=OFF",
        "-DGGML_OPENMP=OFF",
        "-DLLAMA_BUILD_COMMON=OFF",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_TOOLS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_SERVER=OFF",
        "-DLLAMA_BUILD_APP=OFF",
        "-DLLAMA_BUILD_EXPERT_CACHE_TESTS=ON",
        "-DLLAMA_EXPERT_CACHE_GPU_GRAPH_TESTS=ON",
        f"-DLLAMA_EXPERT_CACHE_GPU_BACKEND={backend}",
        f"-DGGML_CUDA={'ON' if backend == 'CUDA' else 'OFF'}",
        f"-DGGML_VULKAN={'ON' if backend == 'Vulkan' else 'OFF'}",
    ]
    if backend == "CUDA":
        args.extend(
            [
                "-DGGML_CUDA_NCCL=OFF",
                "-DGGML_CUDA_GRAPHS=ON",
                "-DGGML_CUDA_FA_ALL_QUANTS=OFF",
            ]
        )
        if arch:
            args.append(f"-DCMAKE_CUDA_ARCHITECTURES={arch}")
    return args


def run(command, timeout):
    print("+ " + subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True, timeout=timeout)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("CUDA", "Vulkan"), required=True)
    parser.add_argument(
        "--build-dir",
        type=Path,
        required=True,
        help="dedicated build directory for this backend/configuration",
    )
    parser.add_argument(
        "--cuda-arch",
        help="CMake CUDA architecture (runtime CUDA defaults to native; use a numeric arch for GPU-less builds)",
    )
    parser.add_argument(
        "--runtime",
        action="store_true",
        help="execute and require normal conformance cases",
    )
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args(argv)
    if not 1 <= args.jobs <= 64:
        parser.error("--jobs must be in 1..64")
    if args.cuda_arch and args.backend != "CUDA":
        parser.error("--cuda-arch applies only to CUDA")
    directory = args.build_dir.resolve()
    arch = args.cuda_arch
    if args.backend == "CUDA" and args.runtime and arch is None:
        arch = "native"
    report = directory / "gpu-conformance.xml"
    try:
        # Self-hosted runners can retain reports from a previous successful run.
        report.unlink(missing_ok=True)
        run(configure_command(args.backend, directory, arch), 600)
        run(
            [
                "cmake",
                "--build",
                str(directory),
                "--config",
                "Release",
                "--parallel",
                str(args.jobs),
                "--target",
                "test-expert-cache",
                "test-expert-cache-api",
                "test-expert-cache-graph",
                "test-expert-cache-gpu-graph",
            ],
            5400,
        )
        if not args.runtime:
            print(
                f"Compiled {args.backend} conformance only; no backend device or runtime was validated."
            )
            return 0
        run(
            [
                "ctest",
                "--test-dir",
                str(directory),
                "-C",
                "Release",
                "-L",
                "expert-cache-gpu",
                "--output-on-failure",
                "--no-tests=error",
                "--output-junit",
                str(report),
            ],
            3600,
        )
        passed, skipped = validate_report(report)
        print(
            f"{args.backend}: {passed} normal cases executed; {skipped} unsupported Metal fusion-off cases skipped."
        )
        print(
            "This is driver/backend correctness coverage, not a throughput or hardware-speed claim."
        )
        return 0
    except (OSError, subprocess.SubprocessError, ValueError, ET.ParseError) as error:
        print(f"GPU conformance: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
