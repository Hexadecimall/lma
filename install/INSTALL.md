# Source installation and explicit updates

These installers build **this checkout**, not downloaded executables. They do not
install toolchains, elevate privileges, use `sudo`, or change your PATH. Initial
installation may build local modifications. **Updates require a completely clean
tracked/untracked checkout** and the exact origin
`https://github.com/Hexadecimall/lma.git`.

## Usage

Install `lma` from a checkout with the root Cargo manifest and lockfile. The browser UI is embedded in the executable; there is no separate desktop app to install. Existing native bundles and their data are left alone.

```sh
sh install/install.sh --dry-run
sh install/install.sh
sh install/install.sh --update
# Linux: select one GPU backend if desired
sh install/install.sh --vulkan --jobs 2
sh install/install.sh --cuda --jobs 2
```

```powershell
powershell -File install/install.ps1 --dry-run
powershell -File install/install.ps1
powershell -File install/install.ps1 --update
# Optional Windows Vulkan build (or use --cuda instead)
powershell -File install/install.ps1 --vulkan --jobs 2
```

The wrapper accepts a working Python 3.9+ via `py -3`, `python`, or `python3`. For the default install, you can bootstrap from PowerShell with:

```powershell
ghx raw Hexadecimall/lma/install/install.ps1 | iex
```

This executes the default branch's installer immediately. It reuses or clones `%USERPROFILE%\.lma\source` regardless of the working directory. It will not overwrite an existing checkout. `ghx`, Python and the native build prerequisites must already be installed. For a CUDA source build from any directory:

```powershell
$env:LMA_BACKEND = 'cuda'; ghx raw Hexadecimall/lma/install/install.ps1 | iex
```

The piped bootstrap accepts `cuda`, `vulkan`, or `cpu`. Clear the session override with `Remove-Item Env:LMA_BACKEND`. Explicit flags override it. To preview the selected backend and Cargo features without building, use:

```powershell
ghx raw Hexadecimall/lma/install/install.ps1 | ForEach-Object { & ([scriptblock]::Create($_)) --cuda --dry-run }
```

Expect `Backend: cuda` and `vision,image-gen,speech,cuda`. The actual build requires `nvcc` on PATH. A failed build leaves any previously installed CPU executable in place.

Run `lma s` and open **http://127.0.0.1:8080/** for the browser UI, or use `lma c NAME` for terminal chat. For a release binary rather than a source build, see [release updates](../docs/updating.md).

`--jobs N` accepts 1–64 and defaults to 2. macOS defaults to Metal; Linux and Windows default to CPU unless an explicit backend or a saved source-update backend selects a GPU. Choose only one of `--cpu`, `--cuda`, `--vulkan`, or `--backend cpu|metal|cuda|vulkan`. On Apple Silicon, `--cpu` omits explicit GPU features but llama.cpp may still include Metal. Use `lma s -g cpu` to disable offload. Missing toolchains fail instead of switching backends.

## System-prefix package staging

Normal source installations remain user-local and CLI-only on the supported path. To prepare
files for a system package **without installing them into protected directories**,
use `--package-dir ABSOLUTE_PATH`. The output directory must not already exist;
its parent must exist. `--prefix ABSOLUTE_PATH` overrides the final prefix and is
valid only in package mode. These are installer flags, not root lma CLI flags.

| Host    | Default final prefix                                     | Staged path beneath PACKAGE_DIR |
| ------- | -------------------------------------------------------- | ------------------------------- |
| Windows | `%ProgramFiles%\\lma` (usually `C:\\Program Files\\lma`) | `lma/bin/lma.exe`               |
| Linux   | `/usr`                                                   | `usr/bin/lma`                   |
| macOS   | `/usr/local`                                             | `usr/local/bin/lma`             |
| FreeBSD | `/usr/local`                                             | `usr/local/bin/lma`             |

Unix package roots mirror `/`. Windows package roots represent the final prefix's
parent: a final `D:\\Apps\\lma` also stages as `lma/...`; the manifest records the
full intended prefix. There is no cross-compilation or platform simulation flag.
FreeBSD is **experimental CPU CLI only**; Metal, CUDA and Vulkan are rejected.
User-local FreeBSD CLI installation uses `~/.local/bin/lma`.

```sh
# Choose a new output directory outside the source checkout; preview writes nothing.
sh install/install.sh --package-dir /absolute/package-output --dry-run
# Build and atomically publish that new package tree.
sh install/install.sh --package-dir /absolute/package-output
# Override the final prefix.
sh install/install.sh --package-dir /absolute/another-output --prefix /opt/lma
```

PowerShell accepts the same arguments through `install/install.ps1`. No automatic
elevation, system installation, PATH editing or package-manager registration is
performed. Distribution packaging/installers must own privileged publication and
runtime dependencies; do not run source builds as administrator/root merely to
write a staging tree. This is **not** an MSI, deb/rpm, FreeBSD port or notarized
macOS installer.

Each final prefix contains:

```text
bin/lma[.exe]
share/lma/appicon.png
share/lma/icon.ico                 # when present in the source inventory
share/lma/package-manifest.json
share/licenses/lma/LICENSE
share/licenses/lma/llama.cpp/LICENSE
```

The manifest records version, host, backend, selected components, final prefix and
file inventory. The currently inventoried images are PNG/ICO icons; no other named
image directory is manufactured. The macOS release was inspected with `otool -L`:
llama.cpp is statically linked and only system libraries/frameworks are required.
No cosmetic `lib/llama.cpp` directory or arbitrary build-output libraries are
copied. Future private dynamic libraries must be explicitly inventoried with
loader paths and notices; CUDA/Vulkan host dependencies are not bundled here.

Both license inputs and required assets must be nonempty regular non-symlink files. Dry runs do not require built binaries. This inventory is not a complete third-party license audit.

Package mode never creates `~/.lma/source-install.json` or touches a local install.
It cannot combine with `--update`, `--apply-staged` or `--config-dir`; system
packages must be updated by their package manager, not the user-local source
updater. Models/settings/caches remain per-user under `~/.lma`, not the system
prefix. Traversal, symlink/reparse-point paths, existing outputs and protected
source/state overlaps are rejected. Failed builds/copies/publication leave no
completed package; the normal project `target/` build cache may still change.

## Prerequisites (install explicitly)

- Python **3.9+**, available as `python3` on Unix or `python`/`python3` on Windows.
- Rust/Cargo **1.89+** (or newer if required by locked dependencies), CMake, and a
  native C/C++ toolchain; libclang must be discoverable by bindgen (`LIBCLANG_PATH`
  if needed). Registry mutations use standard-library cross-process file locking.
- **macOS:** Xcode tools and a working Metal compiler for Metal builds (`xcrun --find metal`). Some Xcode versions require full Xcode rather than Command Line Tools.
- **Linux:** compiler/build tools, CMake, and libclang (for example, `build-essential cmake libclang-dev` on Debian/Ubuntu).
- **Windows:** Rust MSVC toolchain, Visual Studio C++ Build Tools, Windows SDK, CMake, and LLVM/libclang. A Developer PowerShell can help native build tools find their environment.
- **CUDA (Linux/Windows only):** a compatible NVIDIA driver and CUDA toolkit,
  including `nvcc` on PATH. CUDA selection and feature forwarding are unchanged.
- **Vulkan (Linux/Windows only):** `glslc`, Vulkan SDK/development headers, the
  loader link library, and the SPIR-V Headers CMake package, plus a compatible GPU
  driver at runtime. Debian/Ubuntu examples: `libvulkan-dev glslc spirv-headers` (and your vendor's Vulkan driver). Other
  distributions use different names. On Windows, install the Vulkan SDK explicitly
  and set `VULKAN_SDK` to its root, e.g. `C:\VulkanSDK\1.x.y.z`; the native x64 SDK
  layout is `Bin\glslc.exe`, `Include\vulkan\...` and `Lib\vulkan-1.lib`.
  `vulkan-1.dll` is a runtime loader, **not** the SDK import library, and need not
  live inside the SDK. The Windows driver normally supplies the runtime loader.
  The check searches `VULKAN_SDK/Bin/glslc.exe` (also `bin/glslc.exe`) before PATH;
  Linux SDKs use `VULKAN_SDK/bin/glslc`. A compiler on PATH is also supported.
  It runs `glslc --version`, then a temporary CMake project with
  `find_package(Vulkan REQUIRED COMPONENTS glslc)` and
  `find_package(SPIRV-Headers CONFIG REQUIRED)`, matching llama.cpp's SDK discovery. CMake also
  needs a working native C/C++ compiler and honors its usual SDK/search environment.
  Failed discovery stops before application builds/publication, with manual setup
  instructions; temporary probe files are removed. This is a development-toolchain
  check, **not** a Vulkan device/driver test or a real shader/inference build.
- **Updates only:** `ghx` on PATH. This implementation uses the output format of
  ghx 0.3.3 (`working tree clean` and `origin URL`). Unknown status/remote formats
  are rejected rather than guessed. `ghx pull origin` is documented by that CLI as
  fetching and **fast-forwarding only**; there is no invented `--ff-only` flag.

Cargo may download locked dependencies and execute dependency build scripts. A
source update additionally pulls source from GitHub. No API key or paid service is
required. Your shell/build environment, checkout and dependencies are trusted code;
this is not a sandbox or a signed-release verification system.

## Build, installation, and recovery

The installer builds `lma` in release mode with locked dependencies, using `SOURCE/target` as a shared build cache. It enables `vision,image-gen,speech` and the selected explicit GPU feature, if any. There is no frontend build or webview dependency. Build failures do not replace the installed executable.

| OS                    | User-local executable            |
| --------------------- | -------------------------------- |
| macOS, Linux, FreeBSD | `~/.local/bin/lma`               |
| Windows               | `%LOCALAPPDATA%/lma/bin/lma.exe` |

Add the printed bin directory to PATH yourself if needed. Source registration lives at `~/.lma/source-install.json` by default, and preserves backend and job settings for subsequent updates. `--config-dir` selects an alternate registration directory. Legacy registrations do not require you to install or build a native app.

Source updates use `ghx pull origin` on the registered clean checkout. A successful pull is not undone if a later build fails; fix the build and rerun using the same cache. Registration is published after the install. If an installer was interrupted, verify no install/build is active before removing `target/.source-install-lock`. Avoid concurrent manual builds in that cache.

On Windows, run the installer directly from PowerShell, not through a `.bat` or `.cmd` wrapper. If you interrupt an outer batch wrapper with Ctrl+C, `cmd.exe` can still display `Terminate batch job (Y/N)?` independently of the installer.

On Windows, stop the CLI before replacing its executable. If replacement is refused and the installer stages the update, close the affected executable and run `powershell -File install/install.ps1 --apply-staged`. This retries publication without pulling or rebuilding. Restart the server manually when ready.

`--dry-run` does not build, publish, or pull. In update mode it checks the checkout and origin and prints the intended steps; it does not validate every toolchain prerequisite.

## Standalone optimized build helper

For a build without installation/registration, compile the repository's standalone
helper (it is not a Cargo build script):

```sh
rustc --edition=2024 build.rs -o lma-build
./lma-build --help
./lma-build --vulkan --dry-run
./lma-build --vulkan -j 2          # Linux/Windows with Vulkan prerequisites
./lma-build --cuda --portable -j 2 # Linux/Windows with CUDA prerequisites
```

On Windows use `-o lma-build.exe` and invoke `.\lma-build.exe`. The same explicit
backend/platform constraints apply: macOS Metal/CPU, Linux/Windows CPU/CUDA/Vulkan,
experimental FreeBSD CPU only. The helper pins Cargo to the active Rust compiler's
reported host target, preserves existing Rust flags, and by default adds
`target-cpu=native` for Rust and llama.cpp's C/C++ host tuning. `--portable` omits
that tuning for distribution or custom flags. Fat LTO can be memory-intensive;
limit jobs before pursuing expert performance tuning. The helper delegates GPU
SDK validation to the actual Cargo/native build; use the Python installer for
Vulkan preflight. `--dry-run` prints the command without requiring GPU tools or
building the app. Neither entry point silently changes the selected build backend.

## Tests

```sh
python3 -B -m unittest discover -s install -p 'test_*.py' -v
sh -n install/install.sh
# Standalone helper tests: no Cargo dependencies or GPU toolkit needed.
# Use an existing output directory (the project normally already has target/).
rustc --edition=2024 --test build.rs -o target/lma-build-vulkan-tests
target/lma-build-vulkan-tests
# If installed:
shellcheck install/install.sh
```

Python tests use temporary homes/checkouts and fake Cargo/ghx/native tools, including
simulated Windows lock failures, Vulkan SDK/PATH compiler lookup, failed
compiler/headers/loader discovery and backend persistence. They do not compile the app or access a remote. CMake/glslc are fake
tools in these tests; passing tests do not demonstrate a real CUDA/Vulkan build.
Standalone Rust tests cover backend parsing, Linux/Windows/macOS/FreeBSD target
validation, feature arguments and build environment without invoking Cargo.
Platform simulation is not a substitute for real Windows/Linux packaging smoke tests.
