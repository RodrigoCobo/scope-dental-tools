# Gera o instalador completo do Scope: executável (PyInstaller) + imagens + instalador (Inno Setup).
# Uso (na raiz do projeto):  powershell -ExecutionPolicy Bypass -File packaging\installer\build.ps1
$ErrorActionPreference = "Stop"
$root = Resolve-Path "$PSScriptRoot\..\.."
Set-Location $root
$py = "$root\.venv\Scripts\python.exe"
$ver = (& $py -c "import sys; sys.path.insert(0,'src'); import scope; print(scope.__version__)").Trim()
Write-Host "Scope $ver"
& $py -m PyInstaller packaging\scope_scanbody.spec --noconfirm --distpath build\dist --workpath build\work
if ($LASTEXITCODE) { throw "PyInstaller falhou" }
& $py packaging\installer\make_images.py
$iscc = @("$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe", "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe", "$env:ProgramFiles\Inno Setup 6\ISCC.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) { throw "Instale o Inno Setup 6: winget install JRSoftware.InnoSetup" }
& $iscc "/DAppVersion=$ver" packaging\installer\scope.iss
if ($LASTEXITCODE) { throw "Inno Setup falhou" }
Write-Host "Pronto: build\installer\Scope-Setup-$ver.exe"
