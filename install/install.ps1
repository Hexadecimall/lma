# Installs the CLI with its built-in browser UI. Example: -File install/install.ps1 --cuda --jobs 2
$ErrorActionPreference = 'Stop'
# Report the Python installer's own exit status, even if the caller opted into
# treating failed native commands as PowerShell errors (PowerShell 7.3+).
$PSNativeCommandUseErrorActionPreference = $false
$installer = if ($PSScriptRoot) {
    Join-Path $PSScriptRoot 'source_install.py'
} else {
    # Invoke-Expression has no script directory. Require the checkout root.
    Join-Path (Get-Location).Path 'install/source_install.py'
}
if (-not (Test-Path -LiteralPath $installer -PathType Leaf)) {
    throw "Installer support file not found: $installer. Run this wrapper from a complete lma checkout."
}

$probe = "import sys; print('lma-python-ok' if sys.version_info >= (3, 9) else 'unsupported')"
foreach ($name in @('py.exe', 'python.exe', 'python3.exe')) {
    $prefix = @()
    if ($name -eq 'py.exe') { $prefix = @('-3') }
    foreach ($candidate in @(Get-Command $name -CommandType Application -All -ErrorAction SilentlyContinue)) {
        try {
            # Ignore stderr from stale launchers and Windows Store aliases.
            $result = & $candidate.Source @prefix -c $probe 2>$null
            if ($LASTEXITCODE -ne 0 -or $result -notcontains 'lma-python-ok') { continue }
        } catch {
            continue
        }
        & $candidate.Source @prefix $installer @args
        if ($PSScriptRoot) { exit $LASTEXITCODE }
        return
    }
}
throw 'No working Python 3.9+ interpreter found (tried py -3, python, and python3). Install Python or repair PATH, then rerun this installer.'
