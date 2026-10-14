# Build everything and assemble plugin\dist\ ; add -Install to copy into the system plugin folders (VST3/CLAP need admin).
param([switch]$Install)
$ErrorActionPreference = 'Stop'
$env:Path = "$env:USERPROFILE\.cargo\bin;$env:Path"
Set-Location $PSScriptRoot
cargo build --release --workspace
if ($LASTEXITCODE) { throw "build failed" }
$t = "$PSScriptRoot\target\release"
$d = "$PSScriptRoot\dist"
Remove-Item $d -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force "$d\our-tune.vst3\Contents\x86_64-win", "$d\obs\bin\64bit" | Out-Null
Copy-Item "$t\our_tune_plugin.dll" "$d\our-tune.vst3\Contents\x86_64-win\our-tune.vst3"
Copy-Item "$t\our_tune_plugin.dll" "$d\our-tune.clap"
Copy-Item "$t\our_tune_obs.dll" "$d\obs\bin\64bit\our-tune.dll"
Copy-Item "$t\harness.exe" "$d\harness.exe"
if ($Install) {
    $v = "$env:CommonProgramFiles\VST3"; $c = "$env:CommonProgramFiles\CLAP"
    New-Item -ItemType Directory -Force $v, $c | Out-Null
    Copy-Item "$d\our-tune.vst3" $v -Recurse -Force
    Copy-Item "$d\our-tune.clap" $c -Force
    $o = "$env:ProgramData\obs-studio\plugins\our-tune"
    New-Item -ItemType Directory -Force $o | Out-Null
    Copy-Item "$d\obs\bin" $o -Recurse -Force
}
Get-ChildItem $d -Recurse -File | Select-Object FullName, Length
