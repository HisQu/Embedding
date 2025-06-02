@echo off
py -m venv .venv
call .venv\Scripts\activate
echo Upgrading pip...
py -m pip install --upgrade pip
echo Installing requirements from requirements.txt
pip install -r requirements.txt
echo Environment setup complete.
echo Press any key to exit...
pause
exit