@echo off
REM LLM Modifier launcher for Windows (runs from source).
cd /d "%~dp0"
if not exist .venv (
  echo First start: setting things up ^(this takes a few minutes, only once^)...
  py -3 -m venv .venv || python -m venv .venv
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\python -m pip install -r requirements.txt
)
.venv\Scripts\python -m llm_modifier %*
