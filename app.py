"""EduPulse backend: Flask + SQLite, real login, roles, cleaning and ML."""
import io, json, os, re, sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from flask import Flask, abort, g, jsonify, make_response, request, session
from sklearn.linear_model import Ridge
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from werkzeug.security import check_password_hash, generate_password_hash

BASE = Path(__file__).parent
DB = BASE / "edupulse.db"
app = Flask(__name__, static_folder="static", static_url_path="/static")
KEY = BASE / "secret.key"
if not KEY.exists():
    KEY.write_bytes(os.urandom(32))
app.secret_key = KEY.read_bytes()
app.config.update(SESSION_COOKIE_SAMESITE="Lax", SESSION_COOKIE_HTTPONLY=True,
                  MAX_CONTENT_LENGTH=8 * 1024 * 1024)

SCHEMA = """
create table if not exists users(id integer primary key, name text not null,
  email text unique not null, pw text not null, role text not null, usn text default '');
create table if not exists students(id integer primary key, sid text not null,
  att real, intl real, asg real, std real, fin real);
create table if not exists meta(k text primary key, v text);
create table if not exists certs(id integer primary key, student text not null,
  title text not null, issuer text not null, date text, img text, owner integer);
"""
with sqlite3.connect(DB) as _c:
    _c.executescript(SCHEMA)


def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_):
    d = g.pop("db", None)
    if d:
        d.close()


def fail(msg, code=400):
    abort(make_response(jsonify(error=msg), code))


for _code, _msg in {401: "Please sign in.", 403: "You do not have access to this.",
                    404: "Not found.", 413: "File too large."}.items():
    app.register_error_handler(_code, lambda e, m=_msg: (jsonify(error=m), e.code))


def me():
    uid = session.get("uid")
    return db().execute("select * from users where id=?", (uid,)).fetchone() if uid else None


def need(role=None):
    u = me()
    if not u:
        abort(401)
    if role and u["role"] != role:
        abort(403)
    return u


def pub(u):
    return dict(name=u["name"], email=u["email"], role=u["role"], usn=u["usn"])


# ---------------- auth ----------------
@app.post("/api/register")
def register():
    b = request.get_json(silent=True) or {}
    name, email, role, usn = [str(b.get(k, "")).strip() for k in ("name", "email", "role", "usn")]
    pw, email = str(b.get("password", "")), email.lower()
    if not re.match(r"^\S+@\S+\.\S+$", email): fail("Enter a valid email address.")
    if not name: fail("Enter your full name.")
    if len(pw) < 6: fail("Use a password with at least 6 characters.")
    if role not in ("teacher", "student"): fail("Choose a role.")
    if role == "student" and not usn: fail("Enter your USN.")
    if db().execute("select 1 from users where email=?", (email,)).fetchone():
        fail("An account with this email already exists. Sign in instead.")
    c = db().execute("insert into users(name,email,pw,role,usn) values(?,?,?,?,?)",
                     (name, email, generate_password_hash(pw), role, usn if role == "student" else ""))
    db().commit()
    session.clear(); session["uid"] = c.lastrowid
    return jsonify(user=pub(me()))


@app.post("/api/login")
def login():
    b = request.get_json(silent=True) or {}
    u = db().execute("select * from users where email=?", (str(b.get("email", "")).strip().lower(),)).fetchone()
    if not u or not check_password_hash(u["pw"], str(b.get("password", ""))):
        fail("Email or password is incorrect.", 401)
    session.clear(); session["uid"] = u["id"]
    return jsonify(user=pub(u))


@app.post("/api/logout")
def logout():
    session.clear()
    return jsonify(ok=True)


@app.get("/api/me")
def whoami():
    u = me()
    return jsonify(user=pub(u) if u else None)


# ---------------- cleaning + model ----------------
def clean(text):
    """Return (rows, report, error). Duplicates and invalid rows are dropped, gaps filled with the median."""
    try:
        df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, skipinitialspace=True)
    except Exception:
        return None, None, "Could not read this file as CSV."
    df = df[~df.apply(lambda c: c.str.strip()).eq("").all(axis=1)]
    if df.empty: return None, None, "The file has no data rows."
    low = {c.lower().strip(): c for c in df.columns}
    find = lambda rx: next((c for l, c in low.items() if re.search(rx, l)), None)
    ix = {"att": find(r"attend"), "int": find(r"internal|\bcie\b|\bia\b"), "asg": find(r"assign"),
          "std": find(r"study|hour"), "fin": find(r"final|total|result"), "id": find(r"name|usn|^id$|student|roll")}
    names = [("attendance", "att"), ("internal marks", "int"), ("assignment score", "asg"),
             ("study hours", "std"), ("final score", "fin")]
    miss = [n for n, k in names if not ix[k]]
    if miss: return None, None, "Missing column(s): " + ", ".join(miss) + ". Check the header row of your CSV."
    rep = {"read": len(df)}
    key = df.apply(lambda c: c.str.strip().str.lower()).agg("|".join, axis=1)
    dup = key.duplicated()
    rep["dup"] = int(dup.sum()); df = df[~dup]
    num = lambda k: pd.to_numeric(df[ix[k]], errors="coerce")
    X = pd.DataFrame({k: num(k) for k in ("att", "int", "asg", "std")}); y = num("fin")
    pct = X[["att", "int", "asg"]]
    bad = y.isna() | (y < 0) | (y > 100) | ((pct < 0) | (pct > 100)).any(axis=1) | (X["std"] < 0) | (X["std"] > 168)
    rep["inv"] = int(bad.sum())
    X, y, df = X[~bad], y[~bad], df[~bad]
    rep["imp"] = int(X.isna().sum().sum())
    X = X.fillna(X.median()).fillna(0)
    rep["used"] = len(df)
    if len(df) < 10: return None, None, f"At least 10 valid student records are needed. Only {len(df)} remained after cleaning."
    ids = df[ix["id"]].str.strip() if ix["id"] else pd.Series([""] * len(df), index=df.index)
    rows = [dict(id=(ids.iloc[i] or f"Row {i + 1}")[:100], x=[float(v) for v in X.iloc[i]], y=float(y.iloc[i]))
            for i in range(len(df))]
    return rows, rep, None


def train(rows):
    if len(rows) < 10: return None
    X = np.array([r["x"] for r in rows]); y = np.array([r["y"] for r in rows])
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, random_state=42)
    mu, sd = Xa.mean(0), Xa.std(0); sd[sd == 0] = 1
    pr = np.clip(Ridge(alpha=1).fit((Xa - mu) / sd, ya).predict((Xb - mu) / sd), 0, 100)
    cat = lambda a: np.digitize(a, [50, 75])
    ta, pa = cat(yb), cat(pr)
    maj = np.bincount(cat(ya), minlength=3).argmax()
    p, r, f, n = precision_recall_fscore_support(ta, pa, labels=[0, 1, 2], zero_division=0)
    mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1          # deployed model uses all records
    final = Ridge(alpha=1).fit((X - mu) / sd, y)
    return dict(mu=mu.tolist(), sd=sd.tolist(), w=final.coef_.tolist(), ym=float(final.intercept_),
                mae=float(np.abs(yb - pr).mean()), bmae=float(np.abs(yb - ya.mean()).mean()),
                acc=float((ta == pa).mean()), bacc=float((ta == maj).mean()),
                pc=[dict(p=float(p[i]), r=float(r[i]), f=float(f[i]), n=int(n[i])) for i in range(3)],
                macro=[float(p[n > 0].mean()), float(r[n > 0].mean()), float(f[n > 0].mean())],
                pts=[[float(a), float(b)] for a, b in zip(yb, pr)], nt=len(yb), ntr=len(ya))


def meta(k, default=None):
    r = db().execute("select v from meta where k=?", (k,)).fetchone()
    return json.loads(r["v"]) if r else default


def set_meta(k, v):
    db().execute("replace into meta values(?,?)", (k, json.dumps(v)))


def load_rows():
    return [dict(id=r["sid"], x=[r["att"], r["intl"], r["asg"], r["std"]], y=r["fin"])
            for r in db().execute("select * from students order by id")]


# ---------------- data ----------------
@app.get("/api/state")
def state():
    u = need()
    rows = load_rows()
    model = train(rows)
    if u["role"] == "student":     # students never see other students' identities
        for r in rows:
            if r["id"].lower() != u["usn"].lower(): r["id"] = "Anonymous"
        certs = db().execute("select * from certs where lower(student)=lower(?) order by id", (u["usn"],))
    else:
        certs = db().execute("select * from certs order by id")
    certs = [dict(id=c["id"], s=c["student"], t=c["title"], o=c["issuer"], d=c["date"] or "", f=c["img"] or "") for c in certs]
    data = dict(rows=rows, rep=meta("rep"), src=meta("src", "Dataset")) if rows else None
    return jsonify(user=pub(u), data=data, model=model, certs=certs)


@app.post("/api/upload")
def upload():
    need("teacher")
    b = request.get_json(silent=True) or {}
    rows, rep, err = clean(str(b.get("csv", "")))
    if err: fail(err)
    d = db()
    d.execute("delete from students")
    d.executemany("insert into students(sid,att,intl,asg,std,fin) values(?,?,?,?,?,?)",
                  [(r["id"], *r["x"], r["y"]) for r in rows])
    set_meta("rep", rep); set_meta("src", str(b.get("name", "Uploaded file"))[:120]); d.commit()
    return jsonify(ok=True)


@app.post("/api/student")
def add_student():
    need("teacher")
    b = request.get_json(silent=True) or {}
    try:
        sid, x, y = str(b["id"]).strip()[:100], [float(v) for v in b["x"]], float(b["y"])
        ok = sid and len(x) == 4 and all(0 <= v <= 100 for v in x[:3]) and 0 <= x[3] <= 168 and 0 <= y <= 100
    except (KeyError, TypeError, ValueError):
        ok = False
    if not ok: fail("Enter valid values: marks between 0 and 100, study hours up to 168.")
    db().execute("insert into students(sid,att,intl,asg,std,fin) values(?,?,?,?,?,?)", (sid, *x, y))
    rep = meta("rep") or dict(read=0, dup=0, inv=0, imp=0, used=0)
    rep["read"] += 1; rep["used"] += 1
    set_meta("rep", rep)
    if not meta("src"): set_meta("src", "Manual entry")
    db().commit()
    return jsonify(ok=True)


# ---------------- certificates ----------------
@app.post("/api/certs")
def add_cert():
    u = need()
    b = request.get_json(silent=True) or {}
    s = u["usn"] if u["role"] == "student" else str(b.get("s", "")).strip()
    t, o, d, f = (str(b.get(k, "")).strip() for k in ("t", "o", "d", "f"))
    if not (s and t and o): fail("Enter the student, certificate title and issuer.")
    if f and not (f.startswith("data:image/") and len(f) < 1_500_000): fail("Choose an image under 1 MB.")
    db().execute("insert into certs(student,title,issuer,date,img,owner) values(?,?,?,?,?,?)",
                 (s[:100], t[:200], o[:200], d[:20], f, u["id"]))
    db().commit()
    return jsonify(ok=True)


@app.delete("/api/certs/<int:cid>")
def del_cert(cid):
    u = need()
    c = db().execute("select * from certs where id=?", (cid,)).fetchone()
    if not c: abort(404)
    if u["role"] == "student" and c["student"].lower() != u["usn"].lower(): abort(403)
    db().execute("delete from certs where id=?", (cid,)); db().commit()
    return jsonify(ok=True)


@app.get("/")
def index():
    return app.send_static_file("index.html")


if __name__ == "__main__":
    app.run(debug=True, port=5000)
