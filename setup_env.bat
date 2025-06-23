@echo off
python -m venv .venv
call .venv\Scripts\activate
echo Upgrading pip...
python  -m pip install --upgrade pip
echo Installing requirements from requirements.txt
pip install -r requirements.txt
mkdir RG_embedded
echo Environment setup complete.
echo Press any key to exit...
pause
exit