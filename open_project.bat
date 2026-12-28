@echo off
rem Activate flood-abm env, then open this project in VS Code
call "%USERPROFILE%\miniconda3\Scripts\activate.bat" flood-abm
cd /d "%~dp0"
code .
