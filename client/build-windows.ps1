param(
    [string]$Iscc = 'ISCC.exe',
    [string]$OutputDir = (Join-Path $PSScriptRoot 'dist')
)

$ErrorActionPreference = 'Stop'
$compiler = (Get-Command -Name $Iscc -CommandType Application).Source
$output = (New-Item -ItemType Directory -Path $OutputDir -Force).FullName
$temp = [IO.Path]::GetFullPath([IO.Path]::GetTempPath())
$stage = Join-Path $temp ('math2tex-windows-build-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $stage | Out-Null

try {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'client.py') -Destination $stage
    py -3 -m PyInstaller --noconfirm --onefile --console --name math2tex --distpath $stage --workpath (Join-Path $stage 'work') --specpath $stage (Join-Path $stage 'client.py')
    if ($LASTEXITCODE -ne 0) { throw 'PyInstaller failed.' }

    $definition = Join-Path $stage 'windows-installer.iss'
    $script = Get-Content -Raw -Encoding utf8 -LiteralPath (Join-Path $PSScriptRoot 'windows-installer.iss')
    [IO.File]::WriteAllText($definition, $script, [Text.UTF8Encoding]::new($true))
    & $compiler "-o$output" $definition
    if ($LASTEXITCODE -ne 0) { throw 'Inno Setup compilation failed.' }

    $archive = Join-Path $output 'math2tex-client.zip'
    Compress-Archive -LiteralPath (Join-Path $output 'Math2Tex-Setup.exe'), (Join-Path $PSScriptRoot 'README.txt') -DestinationPath $archive -Force
    Get-FileHash -Algorithm SHA256 -LiteralPath $archive
} finally {
    $resolved = (Resolve-Path -LiteralPath $stage).ProviderPath
    if ([IO.Path]::GetDirectoryName($resolved) -eq $temp.TrimEnd('\') -and
        [IO.Path]::GetFileName($resolved) -like 'math2tex-windows-build-*') {
        Remove-Item -LiteralPath $resolved -Recurse -Force
    }
}
