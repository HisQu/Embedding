@echo off
python -m venv venv
call .venv\Scripts\activate
echo Initialising submodules ...
git submodule sync
git submodule update --init
cd RG_data
git fetch origin
git checkout feature/resolving_abr
cd ..
echo Upgrading pip...
python  -m pip install --upgrade pip
echo Installing requirements from requirements.txt ...
pip install -r requirements.txt
mkdir RG_embedded
echo Environment setup complete.
echo Press any key to exit...
pause
exit