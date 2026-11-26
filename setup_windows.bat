@echo off
REM Cift tiklayarak kurulum: PowerShell betigini D:\ceng442 hedefiyle calistirir.
REM Ek secenekler icin: setup_windows.bat -WithWhisper -DownloadVectors -DownloadSubtitles
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_windows.ps1" %*
pause
