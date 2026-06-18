@echo off
title VisionSuite - Server
color 0B

set PORT=5000

echo.
echo  ================================
echo   VisionSuite by ZENSTRO
echo  ================================
echo.

:: Kill any old tunnel processes
taskkill /f /im cloudflared.exe >nul 2>&1
taskkill /f /im ngrok.exe >nul 2>&1
timeout /t 2 /nobreak >nul

:: Try Cloudflare Tunnel first (free, no limits, custom domain)
cloudflared --version >nul 2>&1
if not errorlevel 1 (
    echo  [*] Starting Cloudflare Tunnel...
    start "VisionSuite - Cloudflare Tunnel" cmd /k "color 0A && echo. && echo  VisionSuite - Cloudflare Tunnel && echo  Your site: https://vision.zenstro.space && echo. && cloudflared tunnel run visionsuite"
    timeout /t 3 /nobreak >nul
    echo  [OK] Cloudflare Tunnel started
    echo  [OK] Live at: https://vision.zenstro.space
    goto :start_server
)

:: Fallback to ngrok if cloudflared not installed
ngrok version >nul 2>&1
if not errorlevel 1 (
    echo  [*] cloudflared not found, falling back to ngrok...
    start "VisionSuite - ngrok" cmd /k "color 0A && ngrok http %PORT% --region=in"
    timeout /t 3 /nobreak >nul
    echo  [OK] ngrok tunnel started - check ngrok window for URL
    goto :start_server
)

echo  [WARN] No tunnel tool found. Running local only.
echo  Install cloudflared: https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads

:start_server
echo.
echo  Local:  http://localhost:%PORT%
echo.
echo  Press Ctrl+C to stop the server.
echo.

cd /d "%~dp0"
python app.py
pause
