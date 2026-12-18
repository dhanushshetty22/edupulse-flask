# EduPulse (Flask + SQLite)

1. python -m venv venv
2. Windows: venv\Scripts\activate   |  Mac/Linux: source venv/bin/activate
3. pip install -r requirements.txt
4. python app.py
5. Open http://127.0.0.1:5000

Files: app.py (server, database, login, cleaning, ML), static/index.html (interface),
edupulse.db (created on first run), secret.key (created on first run, keep private).
Teachers upload or add records. Students sign up with their USN and see only their own record.
