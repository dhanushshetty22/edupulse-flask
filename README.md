# EduPulse (Flask + SQLite)

## Installation and Setup

1. Create a virtual environment:
   `python -m venv venv`

2. Activate it:
   - Windows: `venv\Scripts\activate`
   - Mac/Linux: `source venv/bin/activate`

3. Install dependencies:
   `pip install -r requirements.txt`

4. Start the application:
   `python app.py`

5. Open your browser:
   `http://127.0.0.1:5000`

## Project Files

- `app.py` – Server, database, login, data cleaning and ML.
- `static/index.html` – User interface.
- `edupulse.db` – Database created on first run.
- `secret.key` – Automatically created; keep private.

## Features

- Teachers can upload or add records.
- Students can sign up using their USN.
- Students can view only their own records.