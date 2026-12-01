@echo off
rem Double-click to start the suspicion-rt demo. The runtime runs inside Ubuntu (WSL);
rem this window shows its log. The dashboard opens in your browser once the models
rem have loaded (~30 s). Press Ctrl+C here to stop it cleanly.
rem Extra options pass through, e.g.  run-demo.cmd --cameras 8
title suspicion-rt demo
cd /d "%~dp0"
echo Starting suspicion-rt. Loading the models takes about 30 seconds...
echo The dashboard opens in your browser when it is ready. If it does not, go to
echo http://localhost:8000 yourself. Press Ctrl+C here to stop.
echo.
wsl -d Ubuntu -- bash scripts/check_memory.sh || (echo Press a key to start anyway, or close this window. & pause >nul)
rem Poll 127.0.0.1, not localhost: Windows PowerShell tries IPv6 first and takes ~2 s
rem to fall back, which made every 2 s poll time out and the browser never open.
start "" /b powershell -NoProfile -Command "for($i=0;$i -lt 300;$i++){try{$s=Invoke-RestMethod http://127.0.0.1:8000/api/state -TimeoutSec 5; if($s.gpu_ready){Start-Process 'http://localhost:8000'; break}}catch{}; Start-Sleep 1}"
wsl -d Ubuntu -- bash scripts/wsl_run.sh python -m srt.run --config configs/demo.yaml %*
echo.
echo suspicion-rt has stopped.
pause
