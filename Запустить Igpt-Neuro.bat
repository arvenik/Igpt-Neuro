@echo off
chcp 65001 >nul
cd /d "%~dp0"
start "" pythonw gui.py
if errorlevel 1 python gui.py
