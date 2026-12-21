param(
    [string]$OutputDirectory = (Join-Path (Split-Path -Parent $PSScriptRoot) "dist")
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Project = Join-Path $RepoRoot "pyproject.toml"
$VersionMatch = Select-String -Path $Project -Pattern '^version = "([^"]+)"$'
if (-not $VersionMatch) {
    throw "Could not read the package version from pyproject.toml."
}
$AppVersion = $VersionMatch.Matches[0].Groups[1].Value

$Compiler = Join-Path ${env:ProgramFiles(x86)} "Inno Setup 6\ISCC.exe"
if (-not (Test-Path -LiteralPath $Compiler)) {
    $CompilerCommand = Get-Command "ISCC.exe" -ErrorAction SilentlyContinue
    if ($CompilerCommand) {
        $Compiler = $CompilerCommand.Source
    } else {
        throw "Inno Setup 6 is required. Install it before building the Windows installer."
    }
}

$UvCommand = Get-Command "uv.exe" -ErrorAction SilentlyContinue
if (-not $UvCommand) {
    throw "uv.exe 0.14.0 is required. Install the verified version with 'python -m pip install --require-hashes --no-deps -r requirements-uv.lock'."
}
$UvVersion = & $UvCommand.Source --version
if ($LASTEXITCODE -ne 0 -or $UvVersion -notmatch '^uv 0\.14\.0(?: |$)') {
    throw "The Windows installer must be built with verified uv 0.14.0."
}
$InstallerLock = Join-Path $RepoRoot "requirements-installer.lock"
if (-not (Test-Path -LiteralPath $InstallerLock -PathType Leaf)) {
    throw "The hash-pinned installer dependency lock is missing."
}

New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
$OutputDirectory = (Resolve-Path -LiteralPath $OutputDirectory).Path
$StageRoot = Join-Path ([System.IO.Path]::GetTempPath()) "SatSceneStudio-Windows-$PID"
if (Test-Path -LiteralPath $StageRoot) {
    throw "Refusing to overwrite the staging directory: $StageRoot"
}
$SourceDir = Join-Path $StageRoot "source"
New-Item -ItemType Directory -Force -Path $SourceDir | Out-Null

try {
    $TrackedFiles = & git -C $RepoRoot ls-files
    if ($LASTEXITCODE -ne 0) {
        throw "Could not list tracked project files."
    }

    $IncludedRoots = @("src/", "configs/", "runs/")
    $IncludedFiles = @("LICENSE", "README.md", "pyproject.toml")
    foreach ($RelativePath in $TrackedFiles) {
        $NormalizedPath = $RelativePath.Replace("\", "/")
        $IncludeFile = $IncludedFiles -contains $NormalizedPath
        $IncludeDirectory = $false
        foreach ($Root in $IncludedRoots) {
            if ($NormalizedPath.StartsWith($Root, [System.StringComparison]::Ordinal)) {
                $IncludeDirectory = $true
                break
            }
        }
        if (-not ($IncludeFile -or $IncludeDirectory)) {
            continue
        }

        $From = Join-Path $RepoRoot $RelativePath
        if (-not (Test-Path -LiteralPath $From -PathType Leaf)) {
            continue
        }
        $To = Join-Path $SourceDir $RelativePath
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $To) | Out-Null
        Copy-Item -LiteralPath $From -Destination $To
    }

    Copy-Item -LiteralPath $InstallerLock -Destination (Join-Path $SourceDir "requirements-installer.lock")

    $UvExe = Join-Path $StageRoot "uv.exe"
    Copy-Item -LiteralPath $UvCommand.Source -Destination $UvExe
    $InstallScript = Join-Path $RepoRoot "packaging\windows\InstallDependencies.ps1"
    $InstallerDefinition = Join-Path $RepoRoot "packaging\windows\SatSceneStudio.iss"
    $CompilerArguments = @(
        "/DAppVersion=$AppVersion",
        "/DSourceDir=$SourceDir",
        "/DUvExe=$UvExe",
        "/DInstallScript=$InstallScript",
        "/DOutputDir=$OutputDirectory",
        $InstallerDefinition
    )
    & $Compiler @CompilerArguments
    if ($LASTEXITCODE -ne 0) {
        throw "Inno Setup failed with exit code $LASTEXITCODE."
    }
} finally {
    if (Test-Path -LiteralPath $StageRoot) {
        Remove-Item -LiteralPath $StageRoot -Recurse -Force
    }
}
