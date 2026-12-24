# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Standalone installer for NVIDIA Hyperflare (Flare) on Windows 11 (amd64, arm64).
# Installs verified release binaries (flare.exe and flare-app.exe) with license
# notices and install.json metadata for standalone background updates.

[CmdletBinding()]
param(
    [string]$Version = '',
    [string]$InstallDir = '',
    [switch]$NoAutoUpdate,
    [switch]$NoShortcut,
    [switch]$NoPath,
    [switch]$Uninstall,
    [string]$ReleaseBaseUrl = 'https://github.com/NVIDIA/hyperflare-inference/releases'
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

if ([string]::IsNullOrWhiteSpace($InstallDir)) {
    if ([string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        throw 'LOCALAPPDATA is not set.'
    }
    $InstallDir = Join-Path $env:LOCALAPPDATA 'Programs\Flare'
}
$InstallDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($InstallDir)
$ShortcutPath = if (-not [string]::IsNullOrWhiteSpace($env:APPDATA)) {
    Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs\Flare.lnk'
} else {
    ''
}

function Broadcast-EnvironmentChange {
    try {
        if (-not ('FlareInstaller.NativeMethods' -as [type])) {
            Add-Type -Namespace 'FlareInstaller' -Name 'NativeMethods' -MemberDefinition @'
[DllImport("user32.dll", SetLastError = true, CharSet = CharSet.Auto)]
public static extern IntPtr SendMessageTimeout(
    IntPtr hWnd, uint Msg, UIntPtr wParam, string lParam,
    uint fuFlags, uint uTimeout, out UIntPtr lpdwResult);
'@
        }
        $result = [UIntPtr]::Zero
        [void][FlareInstaller.NativeMethods]::SendMessageTimeout(
            [IntPtr]0xffff, 0x001A, [UIntPtr]::Zero, 'Environment', 2, 5000, [ref]$result
        )
    } catch {
    }
}

function Get-RawUserPath {
    $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $false)
    if ($null -eq $key) {
        return ''
    }
    try {
        $raw = $key.GetValue('Path', '', [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
        if ($null -eq $raw) {
            return ''
        }
        return [string]$raw
    } finally {
        $key.Close()
    }
}

function Set-RawUserPath {
    param([string]$Value)
    $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
    if ($null -eq $key) {
        $key = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey('Environment')
    }
    try {
        $key.SetValue('Path', $Value, [Microsoft.Win32.RegistryValueKind]::ExpandString)
    } finally {
        $key.Close()
    }
    Broadcast-EnvironmentChange
}

function Remove-FromUserPath {
    param([string]$Directory)
    $current = Get-RawUserPath
    if ([string]::IsNullOrEmpty($current)) {
        return
    }
    $normalized = $Directory.TrimEnd('\')
    $parts = @($current -split ';' | Where-Object {
        -not [string]::IsNullOrWhiteSpace($_) -and
        $_.Trim().TrimEnd('\') -ine $normalized
    })
    $updated = $parts -join ';'
    if ($updated -ne $current) {
        Set-RawUserPath -Value $updated
    }
}

function Add-ToUserPath {
    param([string]$Directory)
    $normalized = $Directory.TrimEnd('\')
    $current = Get-RawUserPath
    $entries = @()
    if (-not [string]::IsNullOrEmpty($current)) {
        $entries = @($current -split ';' | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    }
    $present = $entries | Where-Object { $_.Trim().TrimEnd('\') -ieq $normalized }
    $added = $false
    if (-not $present) {
        $updated = if ($entries.Count -gt 0) { ($entries + $Directory) -join ';' } else { $Directory }
        Set-RawUserPath -Value $updated
        $added = $true
    }
    $sessionEntries = @($env:Path -split ';' | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    $sessionPresent = $sessionEntries | Where-Object { $_.Trim().TrimEnd('\') -ieq $normalized }
    if (-not $sessionPresent) {
        $env:Path = "$Directory;$env:Path"
    }
    return $added
}

function Read-InstallMetadata {
    param([string]$Directory)
    $metaPath = Join-Path $Directory 'install.json'
    if (-not (Test-Path -LiteralPath $metaPath -PathType Leaf)) {
        return $null
    }
    try {
        $meta = Get-Content -LiteralPath $metaPath -Raw | ConvertFrom-Json
        if ($meta.schema_version -eq 1 -and $meta.method -eq 'installer') {
            return $meta
        }
        return $null
    } catch {
        return $null
    }
}

function Test-InstallerOwnedDir {
    param([string]$Directory)
    return ($null -ne (Read-InstallMetadata -Directory $Directory))
}

function Assert-InstallDirAvailable {
    param([string]$Directory)
    if (-not (Test-Path -LiteralPath $Directory)) {
        return
    }
    if (-not (Test-Path -LiteralPath $Directory -PathType Container)) {
        throw "Refusing to install into ${Directory}: path exists and is not a directory."
    }
    $firstEntry = Get-ChildItem -LiteralPath $Directory -Force -ErrorAction Stop | Select-Object -First 1
    if ($null -ne $firstEntry -and -not (Test-InstallerOwnedDir -Directory $Directory)) {
        throw "Refusing to install into ${Directory}: directory is not empty and lacks installer install.json (method=installer)."
    }
}

function Get-UpdateLockPath {
    param([string]$Directory)
    $trimmed = $Directory.TrimEnd('\', '/')
    $parent = [System.IO.Path]::GetDirectoryName($trimmed)
    $name = [System.IO.Path]::GetFileName($trimmed)
    if ([string]::IsNullOrEmpty($parent) -or [string]::IsNullOrEmpty($name)) {
        throw "Invalid install directory: '$Directory'."
    }
    return (Join-Path $parent ".$name.flare-update.lock")
}

function Try-AcquireUpdateLock {
    param([string]$Directory)
    $lockPath = Get-UpdateLockPath -Directory $Directory
    $lockParent = [System.IO.Path]::GetDirectoryName($lockPath)
    if (-not [string]::IsNullOrEmpty($lockParent)) {
        New-Item -ItemType Directory -Path $lockParent -Force | Out-Null
    }
    try {
        return [System.IO.File]::Open(
            $lockPath,
            [System.IO.FileMode]::OpenOrCreate,
            [System.IO.FileAccess]::Write,
            [System.IO.FileShare]::None
        )
    } catch [System.IO.IOException] {
        throw "Another Flare update or install is in progress (lock held: $lockPath)."
    }
}

if ($Uninstall) {
    $updateLock = $null
    if (Test-Path -LiteralPath $InstallDir) {
        if (-not (Test-InstallerOwnedDir -Directory $InstallDir)) {
            throw "Refusing to remove ${InstallDir}: missing installer install.json (method=installer)."
        }
        $updateLock = Try-AcquireUpdateLock -Directory $InstallDir
    }
    try {
        $existingMeta = $null
        if (Test-Path -LiteralPath $InstallDir) {
            $existingMeta = Read-InstallMetadata -Directory $InstallDir
            if ($null -eq $existingMeta) {
                throw "Refusing to remove ${InstallDir}: missing installer install.json (method=installer)."
            }
        }
        if (-not [string]::IsNullOrEmpty($ShortcutPath) -and (Test-Path -LiteralPath $ShortcutPath)) {
            $removeShortcut = $false
            try {
                $shell = New-Object -ComObject WScript.Shell
                $shortcut = $shell.CreateShortcut($ShortcutPath)
                $targetPath = [string]$shortcut.TargetPath
                $dirPrefix = $InstallDir.TrimEnd('\') + '\'
                if (-not [string]::IsNullOrWhiteSpace($targetPath) -and
                    [System.IO.Path]::GetFullPath($targetPath).StartsWith($dirPrefix, [StringComparison]::OrdinalIgnoreCase)) {
                    $removeShortcut = $true
                }
            } catch {
            }
            if ($removeShortcut) {
                Remove-Item -LiteralPath $ShortcutPath -Force
                Write-Host "Removed $ShortcutPath"
            } else {
                Write-Host "Skipped $ShortcutPath (target is outside $InstallDir)"
            }
        }
        if ($null -ne $existingMeta -and $existingMeta.added_to_path -eq $true) {
            Remove-FromUserPath -Directory $InstallDir
        }
        if (Test-Path -LiteralPath $InstallDir) {
            Remove-Item -LiteralPath $InstallDir -Recurse -Force
            Write-Host "Removed $InstallDir"
        } else {
            Write-Host "Nothing to remove at $InstallDir"
        }
    } finally {
        if ($null -ne $updateLock) {
            $updateLock.Dispose()
        }
    }
    Write-Host 'Configuration and caches under %LOCALAPPDATA%\Flare were preserved.'
    return
}

try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
} catch {
}

function Get-HostArch {
    try {
        $osArch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString()
        switch ($osArch) {
            'X64'   { return 'amd64' }
            'Arm64' { return 'arm64' }
            default { throw "Unsupported Windows architecture '$osArch' (supported: x64, arm64)." }
        }
    } catch {
        $raw = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
        switch ($raw) {
            'AMD64' { return 'amd64' }
            'ARM64' { return 'arm64' }
            default { throw "Unsupported Windows architecture '$raw' (supported: AMD64, ARM64)." }
        }
    }
}

function Assert-ValidVersion {
    param([string]$Value)
    if ([string]::IsNullOrWhiteSpace($Value) -or $Value.Contains('..') -or $Value -notmatch '^[A-Za-z0-9._+-]+$') {
        throw "Invalid release version: '$Value'"
    }
}

function Normalize-Tag {
    param([string]$Value)
    if ($Value -match '^[0-9]') {
        return "v$Value"
    }
    return $Value
}

function Strip-VersionPrefix {
    param([string]$Tag)
    if ($Tag -match '^v([0-9].*)$') {
        return $Matches[1]
    }
    return $Tag
}

function Resolve-LatestTag {
    param([string]$BaseUrl)
    $latestUrl = "$($BaseUrl.TrimEnd('/'))/latest"
    $location = $null
    foreach ($method in @('HEAD', 'GET')) {
        $request = [System.Net.HttpWebRequest]::Create($latestUrl)
        $request.Method = $method
        $request.AllowAutoRedirect = $false
        $request.UserAgent = 'flare-installer'
        $request.Timeout = 30000
        try {
            $response = $request.GetResponse()
            try {
                $status = [int]$response.StatusCode
                if ($status -ge 300 -and $status -lt 400) {
                    $location = $response.Headers['Location']
                    break
                }
                $location = $response.ResponseUri.AbsoluteUri
                break
            } finally {
                $response.Close()
            }
        } catch [System.Net.WebException] {
            if ($_.Exception.Response) {
                $resp = $_.Exception.Response
                try {
                    $status = [int]$resp.StatusCode
                    if ($status -ge 300 -and $status -lt 400) {
                        $location = $resp.Headers['Location']
                        break
                    }
                    if ($method -eq 'HEAD' -and $status -eq 405) {
                        continue
                    }
                } finally {
                    $resp.Close()
                }
            }
            throw "Failed to resolve latest release from ${latestUrl}: $($_.Exception.Message)"
        }
    }
    if ([string]::IsNullOrWhiteSpace($location) -or $location -notmatch '/tag/([^/?#]+)') {
        throw "Latest release URL '$latestUrl' did not redirect to a release tag (got '$location')."
    }
    $tag = $Matches[1]
    Assert-ValidVersion -Value $tag
    return $tag
}

function Lookup-Sha256 {
    param([string]$SumsPath, [string]$AssetName)
    foreach ($line in (Get-Content -LiteralPath $SumsPath)) {
        $trimmed = $line.Trim()
        if ([string]::IsNullOrEmpty($trimmed)) {
            continue
        }
        if ($trimmed -match '^([0-9A-Fa-f]{64})\s+\*?(\./)?(.+)$') {
            if ($Matches[3].Trim() -eq $AssetName) {
                return $Matches[1].ToLowerInvariant()
            }
        }
    }
    throw "SHA256SUMS does not contain an entry for $AssetName."
}

function Get-FileSha256Hex {
    param([string]$Path)
    $sha256 = [System.Security.Cryptography.SHA256]::Create()
    $stream = [System.IO.File]::OpenRead($Path)
    try {
        $hashBytes = $sha256.ComputeHash($stream)
        return ([System.BitConverter]::ToString($hashBytes)).Replace('-', '').ToLowerInvariant()
    } finally {
        $stream.Dispose()
        $sha256.Dispose()
    }
}

function Write-Utf8NoBom {
    param([string]$Path, [string]$Content)
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($Path, $Content, $utf8NoBom)
}

Assert-InstallDirAvailable -Directory $InstallDir

$arch = Get-HostArch
if (-not [string]::IsNullOrWhiteSpace($Version)) {
    Assert-ValidVersion -Value $Version
    $tag = Normalize-Tag -Value $Version
} else {
    $tag = Resolve-LatestTag -BaseUrl $ReleaseBaseUrl
}
$resolvedVersion = Strip-VersionPrefix -Tag $tag
$asset = "flare-windows-$arch.zip"
$downloadBase = "$($ReleaseBaseUrl.TrimEnd('/'))/download/$tag"

$tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("flare-install-" + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tempRoot -Force | Out-Null

try {
    Write-Host "Installing Flare $resolvedVersion ($asset)..."

    $sumsPath = Join-Path $tempRoot 'SHA256SUMS'
    $archivePath = Join-Path $tempRoot $asset
    Invoke-WebRequest -UseBasicParsing -Uri "$downloadBase/SHA256SUMS" -OutFile $sumsPath
    Invoke-WebRequest -UseBasicParsing -Uri "$downloadBase/$asset" -OutFile $archivePath

    $expectedSha = Lookup-Sha256 -SumsPath $sumsPath -AssetName $asset
    $actualSha = Get-FileSha256Hex -Path $archivePath
    if ($actualSha -ne $expectedSha) {
        throw "SHA-256 mismatch for ${asset}: expected $expectedSha, got $actualSha."
    }

    $extractDir = Join-Path $tempRoot 'extract'
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::ExtractToDirectory($archivePath, $extractDir)

    $stagedDir = Join-Path $extractDir 'flare'
    $stagedCli = Join-Path $stagedDir 'flare.exe'
    if (-not (Test-Path -LiteralPath $stagedCli -PathType Leaf)) {
        throw "Archive $asset does not contain flare/flare.exe."
    }

    $reported = (& $stagedCli --version | Out-String).Trim()
    if ($LASTEXITCODE -ne 0) {
        throw "Downloaded flare.exe --version exited with code $LASTEXITCODE."
    }
    if ($reported -ne "flare $resolvedVersion") {
        throw "Downloaded flare.exe reported '$reported'; expected 'flare $resolvedVersion'."
    }

    $updateLock = Try-AcquireUpdateLock -Directory $InstallDir

    $existingMeta = $null
    try {
        Assert-InstallDirAvailable -Directory $InstallDir
        $existingMeta = Read-InstallMetadata -Directory $InstallDir
        $installDirExisted = Test-Path -LiteralPath $InstallDir
        New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null

        # Best-effort sweep of prior backup executables, staging dirs, and failed rollback entries.
        Get-ChildItem -LiteralPath $InstallDir -Force -ErrorAction SilentlyContinue | ForEach-Object {
            $entryName = $_.Name
            $isStaleBackup = $entryName.EndsWith('.old.exe', [StringComparison]::OrdinalIgnoreCase) -or
                ($entryName.StartsWith('.', [StringComparison]::Ordinal) -and $entryName.EndsWith('.old', [StringComparison]::OrdinalIgnoreCase)) -or
                $entryName.StartsWith('.staging-', [StringComparison]::OrdinalIgnoreCase) -or
                $entryName.EndsWith('.failed', [StringComparison]::OrdinalIgnoreCase)
            if ($isStaleBackup) {
                try { Remove-Item -LiteralPath $_.FullName -Recurse -Force -ErrorAction Stop } catch {}
            }
        }

        $nonce = [Guid]::NewGuid().ToString('N').Substring(0, 8)
        $stagedItems = @(Get-ChildItem -LiteralPath $stagedDir -Force)
        $backupTargets = New-Object System.Collections.Generic.List[string]
        foreach ($name in @('flare.exe', 'flare-app.exe', 'licenses', 'third_party')) {
            if (-not $backupTargets.Contains($name)) {
                $backupTargets.Add($name)
            }
        }
        foreach ($item in $stagedItems) {
            if (-not $backupTargets.Contains($item.Name)) {
                $backupTargets.Add($item.Name)
            }
        }

        # Keep the complete old set until all staged replacements land.
        $movedBackups = New-Object System.Collections.Generic.List[object]
        $placedPaths = New-Object System.Collections.Generic.List[string]
        try {
            foreach ($name in $backupTargets) {
                $existingPath = Join-Path $InstallDir $name
                if (Test-Path -LiteralPath $existingPath) {
                    $backupPath = if ($name.EndsWith('.exe', [StringComparison]::OrdinalIgnoreCase)) {
                        $base = [System.IO.Path]::GetFileNameWithoutExtension($name)
                        Join-Path $InstallDir "$base.$PID.$nonce.old.exe"
                    } else {
                        Join-Path $InstallDir ".$name.$PID.$nonce.old"
                    }
                    Move-Item -LiteralPath $existingPath -Destination $backupPath -Force
                    $movedBackups.Add([pscustomobject]@{ Original = $existingPath; Backup = $backupPath })
                }
            }
            foreach ($item in $stagedItems) {
                $destPath = Join-Path $InstallDir $item.Name
                $placedPaths.Add($destPath)
                Copy-Item -LiteralPath $item.FullName -Destination $destPath -Recurse -Force
            }
        } catch {
            for ($i = $placedPaths.Count - 1; $i -ge 0; $i--) {
                $placed = $placedPaths[$i]
                if (Test-Path -LiteralPath $placed) {
                    try {
                        Remove-Item -LiteralPath $placed -Recurse -Force -ErrorAction Stop
                    } catch {
                        $placedName = [System.IO.Path]::GetFileName($placed)
                        $failedPath = Join-Path $InstallDir ".$placedName.$PID.$nonce.failed"
                        try { Move-Item -LiteralPath $placed -Destination $failedPath -Force } catch {}
                    }
                }
            }
            for ($i = $movedBackups.Count - 1; $i -ge 0; $i--) {
                $entry = $movedBackups[$i]
                if (Test-Path -LiteralPath $entry.Backup) {
                    if (Test-Path -LiteralPath $entry.Original) {
                        $origName = [System.IO.Path]::GetFileName($entry.Original)
                        $failedPath = Join-Path $InstallDir ".$origName.$PID.$nonce.failed"
                        try { Move-Item -LiteralPath $entry.Original -Destination $failedPath -Force } catch {}
                    }
                    try { Move-Item -LiteralPath $entry.Backup -Destination $entry.Original -Force } catch {}
                }
            }
            if (-not $installDirExisted -and (Test-Path -LiteralPath $InstallDir)) {
                $remaining = Get-ChildItem -LiteralPath $InstallDir -Force -ErrorAction SilentlyContinue | Select-Object -First 1
                if ($null -eq $remaining) {
                    Remove-Item -LiteralPath $InstallDir -Force -ErrorAction SilentlyContinue
                }
            }
            throw
        }

        foreach ($entry in $movedBackups) {
            try { Remove-Item -LiteralPath $entry.Backup -Recurse -Force -ErrorAction Stop } catch {}
        }

        $addedToPath = $false
        if ($null -ne $existingMeta -and $existingMeta.added_to_path -eq $true) {
            $addedToPath = $true
        }

        $installMeta = [ordered]@{
            schema_version    = 1
            method            = 'installer'
            install_root      = $InstallDir
            auto_update       = (-not $NoAutoUpdate.IsPresent)
            installed_version = $resolvedVersion
            added_to_path     = $addedToPath
        }
        $installJsonTmp = Join-Path $InstallDir ".install.json.$PID.tmp"
        $installJsonPath = Join-Path $InstallDir 'install.json'
        Write-Utf8NoBom -Path $installJsonTmp -Content (($installMeta | ConvertTo-Json -Depth 4) + "`n")
        Move-Item -LiteralPath $installJsonTmp -Destination $installJsonPath -Force

        # Clear any stale background-swap notice or pending commit after an explicit installer run.
        foreach ($stateName in @('update-state.json', 'pending-commit.json')) {
            $statePath = Join-Path $InstallDir $stateName
            if (Test-Path -LiteralPath $statePath) {
                Remove-Item -LiteralPath $statePath -Force -ErrorAction SilentlyContinue
            }
        }

        if (-not $NoPath) {
            try {
                if (Add-ToUserPath -Directory $InstallDir) {
                    $installMeta.added_to_path = $true
                    Write-Utf8NoBom -Path $installJsonTmp -Content (($installMeta | ConvertTo-Json -Depth 4) + "`n")
                    Move-Item -LiteralPath $installJsonTmp -Destination $installJsonPath -Force
                }
            } catch {
                Write-Warning "Could not update User PATH: $($_.Exception.Message)"
            }
        }
    } finally {
        $updateLock.Dispose()
    }

    $desktopExe = Join-Path $InstallDir 'flare-app.exe'
    if (-not $NoShortcut -and -not [string]::IsNullOrEmpty($ShortcutPath) -and (Test-Path -LiteralPath $desktopExe -PathType Leaf)) {
        try {
            $shell = New-Object -ComObject WScript.Shell
            $shortcut = $shell.CreateShortcut($ShortcutPath)
            $shortcut.TargetPath = $desktopExe
            $shortcut.WorkingDirectory = $InstallDir
            $shortcut.Description = 'NVIDIA Hyperflare'
            $shortcut.Save()
        } catch {
            Write-Warning "Could not create Start Menu shortcut: $($_.Exception.Message)"
        }
    }

    Write-Host "Installed Flare $resolvedVersion to $InstallDir"
    if (-not $NoPath) {
        Write-Host 'Open a new terminal if flare is not yet visible on PATH.'
    }
} finally {
    if (Test-Path -LiteralPath $tempRoot) {
        Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}
