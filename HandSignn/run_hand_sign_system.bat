@echo off
title Hand Sign Detection System - Simple Version

cd hand_sign_system

:menu
cls
echo ========================================
echo Hand Sign Detection System - Simple Version
echo ========================================
echo.
echo 1. Collect Training Data
echo 2. Train Model
echo 3. Detect Gestures
echo 4. Exit
echo.
choice /c 1234 /m "Select an option"

if errorlevel 4 goto exit
if errorlevel 3 goto detect
if errorlevel 2 goto train
if errorlevel 1 goto collect

:collect
cls
echo Collecting training data...
echo.
python collect_data.py
echo.
pause
goto menu

:train
cls
echo Training model...
echo.
python train_model.py
echo.
pause
goto menu

:detect
cls
echo Starting gesture detection...
echo.
python detect_gestures.py
echo.
pause
goto menu

:exit
echo.
echo Goodbye!
exit /b