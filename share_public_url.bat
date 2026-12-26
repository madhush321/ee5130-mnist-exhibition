@echo off
title EE5130 MNIST Public Exhibition Link
cd /d "%~dp0"
echo ========================================================
echo   EE5130 MNIST Mini Exhibition - Public HTTPS Launcher
echo ========================================================
echo.
echo [1/2] Starting Streamlit app on 127.0.0.1:8501 ...
start "EE5130 Streamlit Server" cmd /k "cd /d ""%~dp0"" && python -m streamlit run streamlit_app.py --server.port 8501 --server.address 127.0.0.1 --server.headless true --server.enableCORS false --server.enableXsrfProtection false"
timeout /t 4 /nobreak >nul
echo [2/2] Opening free public Cloudflare Quick Tunnel ...
echo Look for the https://*.trycloudflare.com URL below and share it!
echo Keep both windows open while visitors are using the app.
echo.
"%~dp0bin\cloudflared.exe" tunnel --url http://127.0.0.1:8501 --no-autoupdate
pause
