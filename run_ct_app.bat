@echo off
cd /d "%~dp0"
echo ============================================
echo X-ray CT Reconstruction Demo
echo ============================================
echo.
echo Starting Streamlit server...
echo.
echo To stop:
echo   - Use the "Shutdown server" button in the app sidebar (recommended)
echo   - Or close this window
echo.
streamlit run app.py
echo.
echo App stopped.
pause
