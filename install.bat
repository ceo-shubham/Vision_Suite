@echo off
title VisionSuite - Install
color 0B
echo.
echo  ================================
echo   VisionSuite - Installing...
echo  ================================
echo.
python -m pip install --upgrade pip
pip install -r "%~dp0requirements.txt"
echo.
echo  Done. Run start.bat to launch.
pause
