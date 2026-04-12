@echo off
echo =======================================================
echo Setting up the RAG Chatbot Environment...
echo =======================================================

echo 1. Checking/Installing Requirements from requirements.txt...
pip install -r requirements.txt

echo.
echo 2. Starting the Flask Server...
echo Make sure Ollama is running in the background!
python app.py

pause