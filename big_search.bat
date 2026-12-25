@echo off
rem Double-click to search many stars. Close the window to stop; finished batches are already saved.
cd /d "%~dp0"
".venv\Scripts\python.exe" scripts\shared_hunt.py --add-lists ..\_bighunt results --pools deep oldest --stars 1000 --batch 50 --minutes 480 --gpu --workers 2 %*
pause
