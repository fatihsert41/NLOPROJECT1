# CENG442 A1 - Windows kurulum betigi. Her sey D:\ceng442 altina kurulur.
#
# Calistirma (PowerShell, proje klasorunde):
#   powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
# Istege bagli:
#   -Root E:\ceng442        baska bir surucu/klasor
#   -WithWhisper            cevrimdisi konusma tanima (faster-whisper) + YouTube ses indirici (yt-dlp)
#   -DownloadVectors        hazir fastText Turkce vektorlerini indir (cc.tr.300.bin, ~7 GB acilmis)
#   -DownloadSubtitles      etiketsiz havuz icin OpenSubtitles Turkce ilk 3M satir

param(
    [string]$Root = "D:\ceng442",
    [switch]$WithWhisper,
    [switch]$DownloadVectors,
    [switch]$DownloadSubtitles
)
$ErrorActionPreference = "Stop"
$ProjectDir = $PSScriptRoot
$PyVersion = "3.11.9"   # fasttext-wheel icin en guvenli surum (resmi Windows yukleyicisi olan son 3.11)

if (-not (Test-Path (Split-Path $Root -Qualifier))) {
    throw "Surucu bulunamadi: $(Split-Path $Root -Qualifier). -Root ile baska bir yer verin."
}
foreach ($d in @("", "downloads", "vectors", "pool_raw", "ft_work", "pip-cache", "whisper_models", "audio_PRIVATE")) {
    New-Item -ItemType Directory -Force -Path (Join-Path $Root $d) | Out-Null
}
# pip onbellegi ve gecici dosyalar da D: uzerinde kalsin (C: dolmasin)
$env:PIP_CACHE_DIR = Join-Path $Root "pip-cache"
$env:CENG442_HOME = $Root
[Environment]::SetEnvironmentVariable("CENG442_HOME", $Root, "User")

# 1) Python 3.11 (fasttext-wheel hazir paketleri icin). Yoksa D:\ceng442\python311 icine kurulur.
$Python = Join-Path $Root "python311\python.exe"
if (-not (Test-Path $Python)) {
    $found = $null
    try { $v = & py -3.11 -c "import sys;print(sys.executable)" 2>$null; if ($LASTEXITCODE -eq 0) { $found = $v.Trim() } } catch {}
    if ($found) {
        Write-Host "Mevcut Python 3.11 kullanilacak: $found"
        $Python = $found
    } else {
        $inst = Join-Path $Root "downloads\python-$PyVersion-amd64.exe"
        if (-not (Test-Path $inst)) {
            Write-Host "Python $PyVersion indiriliyor..."
            Invoke-WebRequest "https://www.python.org/ftp/python/$PyVersion/python-$PyVersion-amd64.exe" -OutFile $inst
        }
        Write-Host "Python $PyVersion -> $Root\python311 (yalnizca bu kullanici, PATH degismez)"
        Start-Process -Wait -FilePath $inst -ArgumentList @(
            "/quiet", "InstallAllUsers=0", "TargetDir=$Root\python311", "Include_launcher=0",
            "PrependPath=0", "Include_test=0", "Shortcuts=0")
    }
}

# 2) Sanal ortam D:\ceng442\venv
$Venv = Join-Path $Root "venv"
if (-not (Test-Path "$Venv\Scripts\python.exe")) {
    & $Python -m venv $Venv
}
$VPy = "$Venv\Scripts\python.exe"
& $VPy -m pip install --upgrade pip
& $VPy -m pip install -r (Join-Path $ProjectDir "code\requirements.txt")
& $VPy -c "import numpy, pandas, matplotlib, fasttext; print('kutuphaneler tamam: numpy', numpy.__version__)"

if ($WithWhisper) {
    # Yalnizca transkripsiyon taslagi icin; ses dosyalari bilgisayarinizdan cikmaz.
    $env:HF_HOME = Join-Path $Root "whisper_models"
    [Environment]::SetEnvironmentVariable("HF_HOME", $env:HF_HOME, "User")
    & $VPy -m pip install -r (Join-Path $ProjectDir "code\requirements-transcription.txt")
    New-Item -ItemType Directory -Force -Path (Join-Path $Root "drafts"), (Join-Path $Root "teslim"), (Join-Path $Root "youtube") | Out-Null
    Write-Host "Whisper modeli ilk transkripsiyonda $env:HF_HOME icine iner (large-v3-turbo ~1.6 GB)."
}

# 3) Duman testi: sentetik veriyle tum hattin calistigini dogrular
Push-Location (Join-Path $ProjectDir "code")
& $VPy tests\smoke_test.py
Pop-Location

if ($DownloadVectors)   { & $VPy (Join-Path $ProjectDir "code\tools\download.py") vectors --root $Root }
if ($DownloadSubtitles) { & $VPy (Join-Path $ProjectDir "code\tools\download.py") subtitles --root $Root }

Write-Host ""
Write-Host "KURULUM TAMAM."
Write-Host "Ortami etkinlestirmek icin:  $Venv\Scripts\Activate.ps1"
Write-Host "Sonra:  cd code ;  python -m a1.validate --data ..\data"
