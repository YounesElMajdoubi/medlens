Start-Process powershell -ArgumentList '-NoExit', '-Command', '.venv\Scripts\medlens.exe serve'
.venv\Scripts\streamlit.exe run src/medlens/ui/app.py --server.headless true