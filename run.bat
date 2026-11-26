@echo off
echo Installing required packages...
pip install Flask==2.3.3 Flask-SocketIO==5.3.4 Flask-Login==0.6.2 Flask-CORS==4.0.0 pymongo==4.5.0 numpy==1.24.3 python-socketio==5.9.0

echo.
echo Starting AI Interview System...
python app.py
pause