import os
import sqlite3
from datetime import datetime
from typing import List, Tuple

from flask import (
    Flask, request, redirect, url_for, render_template_string,
    send_from_directory, flash
)
from werkzeug.utils import secure_filename

# ---- Config ----
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DB_PATH = os.path.join(BASE_DIR, "lostfound.db")
UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
PROOF_DIR = os.path.join(BASE_DIR, "static", "proofs")
ALLOWED_IMG = {"png", "jpg", "jpeg", "gif", "webp"}
ALLOWED_DOC = {"pdf", "png", "jpg", "jpeg", "webp"}

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(PROOF_DIR, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "dev-only-not-secret")
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB upload cap

# ---- Simple DB helpers ----
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            category TEXT,
            description TEXT,
            location_found TEXT,
            teacher_name TEXT,
            teacher_contact TEXT,
            image_paths TEXT,   -- comma separated
            date_found TEXT DEFAULT CURRENT_TIMESTAMP,
            is_claimed INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS claims (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            item_id INTEGER NOT NULL,
            claimant_name TEXT NOT NULL,
            claimant_email TEXT,
            ownership_proof_text TEXT,
            ownership_proof_file TEXT,
            status TEXT DEFAULT 'submitted', -- submitted | verified | rejected
            submitted_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(item_id) REFERENCES items(id)
        );
        """
    )
    conn.commit()
    conn.close()

init_db()

# ---- File utils ----
def allowed_file(filename: str, allowed: set):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed

def save_files(files, folder, allowed_ext) -> List[str]:
    saved = []
    for f in files:
        if not f or f.filename == "":
            continue
        if allowed_file(f.filename, allowed_ext):
            fname = datetime.now().strftime("%Y%m%d%H%M%S%f") + "_" + secure_filename(f.filename)
            path = os.path.join(folder, fname)
            f.save(path)
            saved.append(fname)
    return saved

# ---- Simple NLP-ish search (TF-IDF over title+desc+category+location) ----
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def fetch_items(conn) -> List[sqlite3.Row]:
    return conn.execute("SELECT * FROM items WHERE is_claimed=0 ORDER BY date_found DESC").fetchall()

def build_corpus(rows) -> Tuple[List[str], List[int]]:
    docs, ids = [], []
    for r in rows:
        text = " ".join(
            str(x or "") for x in [
                r["title"], r["description"], r["category"], r["location_found"], r["teacher_name"]
            ]
        )
        docs.append(text)
        ids.append(r["id"])
    return docs, ids

def search_items(query: str, top_k: int = 8):
    conn = get_db()
    rows = fetch_items(conn)
    if not rows:
        return [], []

    docs, ids = build_corpus(rows)
    vectorizer = TfidfVectorizer(ngram_range=(1,2), lowercase=True, min_df=1)
    X = vectorizer.fit_transform(docs)
    q_vec = vectorizer.transform([query])
    sims = cosine_similarity(q_vec, X).ravel()
    ranked = sorted(zip(ids, rows, sims), key=lambda x: x[2], reverse=True)

    # Results + lightweight suggestions (top tokens/phrases from corpus that co-occur)
    # Here suggestions are simply the top titles/locations from top matches.
    results = [ (rid, r, float(score)) for rid, r, score in ranked[:top_k] if score > 0.01 ]
    suggestions = []
    for _, r, _ in ranked[:min(15, len(ranked))]:
        if r["category"] and r["category"] not in suggestions:
            suggestions.append(r["category"])
        if r["location_found"] and r["location_found"] not in suggestions:
            suggestions.append(r["location_found"])
        if len(suggestions) >= 6:
            break
    conn.close()
    return results, suggestions

# ---- Templates (Jinja inline for a single-file MVP) ----
BASE_HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Campus Lost & Found</title>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    body{font-family:system-ui,-apple-system,Segoe UI,Roboto,Arial,sans-serif;margin:0;background:#f6f8fb;color:#111}
    header{background:#0f172a;color:#fff;padding:16px 24px}
    header a{color:#fff;margin-right:16px;text-decoration:none;font-weight:600}
    main{max-width:1000px;margin:24px auto;padding:0 16px}
    .card{background:#fff;border:1px solid #e5e7eb;border-radius:14px;padding:16px;margin:12px 0;box-shadow:0 1px 2px rgba(0,0,0,.04)}
    label{display:block;font-size:14px;margin:8px 0 4px}
    input,select,textarea{width:100%;padding:10px;border-radius:10px;border:1px solid #cbd5e1}
    button{padding:10px 14px;border:0;border-radius:10px;background:#111827;color:#fff;cursor:pointer}
    button.secondary{background:#1f2937}
    .grid{display:grid;gap:12px}
    .grid2{grid-template-columns:1fr 1fr}
    .muted{color:#475569;font-size:13px}
    .thumb{width:110px;height:110px;object-fit:cover;border:1px solid #e5e7eb;border-radius:10px;margin-right:8px}
    .row{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
    .pill{display:inline-block;background:#eef2ff;border:1px solid #c7d2fe;color:#3730a3;padding:4px 8px;border-radius:999px;font-size:12px;margin:2px}
    .flash{background:#ecfccb;border:1px solid #a3e635;color:#365314;padding:10px;border-radius:10px;margin:8px 0}
    a{color:#0ea5e9}
  </style>
</head>
<body>
<header>
  <a href="{{ url_for('home') }}">🏫 Campus Lost & Found</a>
  <a href="{{ url_for('report_found') }}">+ Report Found Item</a>
  <a href="{{ url_for('search') }}">🔎 Search Items</a>
</header>
<main>
  {% with messages = get_flashed_messages() %}
    {% if messages %}
      {% for m in messages %}<div class="flash">{{ m }}</div>{% endfor %}
    {% endif %}
  {% endwith %}
  {% block content %}{% endblock %}
</main>
</body>
</html>
"""

HOME_HTML = """
{% extends "base.html" %}
{% block content %}
  <div class="card">
    <h2>Welcome</h2>
    <p>This portal helps students and staff report found items, and helps owners locate and claim them with proof.</p>
    <p><a href="{{ url_for('report_found') }}">Report a Found Item</a> · <a href="{{ url_for('search') }}">Search for Your Item</a></p>
  </div>
  <div class="card">
    <h3>Recent Unclaimed Items</h3>
    <div class="grid grid2">
      {% for r in items %}
        <div class="card">
          <strong>{{ r.title }}</strong><br>
          <span class="muted">{{ r.category or 'Uncategorized' }} • Found at {{ r.location_found or 'Unknown' }}</span><br>
          <div class="row" style="margin-top:6px;">
            {% if r.image_paths %}
              {% for p in r.image_paths.split(",") if p %}
                <img class="thumb" src="{{ url_for('uploaded_file', filename=p) }}" alt="item">
              {% endfor %}
            {% endif %}
          </div>
          <p class="muted">{{ (r.description or '')[:160] }}{% if r.description and r.description|length>160 %}...{% endif %}</p>
          <a href="{{ url_for('claim', item_id=r.id) }}"><button>Claim</button></a>
        </div>
      {% endfor %}
    </div>
  </div>
{% endblock %}
"""

REPORT_HTML = """
{% extends "base.html" %}
{% block content %}
  <form class="card" method="post" enctype="multipart/form-data">
    <h2>Report a Found Item</h2>
    <label>Title *</label>
    <input name="title" required placeholder="e.g., Black backpack with laptop stickers">

    <div class="grid grid2">
      <div>
        <label>Category</label>
        <input name="category" placeholder="e.g., Electronics, Bag, ID Card">
      </div>
      <div>
        <label>Location Found</label>
        <input name="location_found" placeholder="e.g., Library, Room B-204">
      </div>
    </div>

    <div class="grid grid2">
      <div>
        <label>Teacher Given To</label>
        <input name="teacher_name" placeholder="e.g., Prof. Sharma">
      </div>
      <div>
        <label>Teacher Contact</label>
        <input name="teacher_contact" placeholder="email or phone">
      </div>
    </div>

    <label>Description</label>
    <textarea name="description" rows="4" placeholder="Distinctive marks, serials, contents..."></textarea>

    <label>Photos (up to 4)</label>
    <input type="file" name="images" accept="image/*" multiple>

    <div style="margin-top:12px;">
      <button type="submit">Submit</button>
      <a href="{{ url_for('home') }}"><button type="button" class="secondary">Cancel</button></a>
    </div>
  </form>
{% endblock %}
"""

SEARCH_HTML = """
{% extends "base.html" %}
{% block content %}
  <div class="card">
    <h2>Search Lost Items</h2>
    <form method="get">
      <input name="q" value="{{ q or '' }}" placeholder="Try 'black wallet library' or a teacher/classroom">
      <div style="margin-top:8px;"><button type="submit">Search</button></div>
    </form>
    {% if suggestions %}
      <p class="muted">Suggestions:
      {% for s in suggestions %}
        <a class="pill" href="{{ url_for('search', q=s) }}">{{ s }}</a>
      {% endfor %}
      </p>
    {% endif %}
  </div>

  {% if q is not none %}
    <div class="card">
      <h3>Results for “{{ q }}”</h3>
      {% if results %}
        {% for rid, r, score in results %}
          <div class="card">
            <div class="row" style="justify-content:space-between;">
              <div>
                <strong>{{ r.title }}</strong>
                <span class="muted"> • similarity {{ '%.2f' % score }}</span>
              </div>
              <a href="{{ url_for('claim', item_id=r.id) }}"><button>Claim</button></a>
            </div>
            <span class="muted">{{ r.category or 'Uncategorized' }} • Found at {{ r.location_found or 'Unknown' }}</span><br>
            <span class="muted">Given to: {{ r.teacher_name or 'Not specified' }}{{ ' (' + r.teacher_contact + ')' if r.teacher_contact else '' }}</span>
            {% if r.image_paths %}
              <div class="row" style="margin-top:6px;">
              {% for p in r.image_paths.split(",") if p %}
                <img class="thumb" src="{{ url_for('uploaded_file', filename=p) }}" alt="item">
              {% endfor %}
              </div>
            {% endif %}
            <p class="muted">{{ r.description }}</p>
          </div>
        {% endfor %}
      {% else %}
        <p>No close matches found. Try broader keywords like a location or category.</p>
      {% endif %}
    </div>
  {% endif %}
{% endblock %}
"""

CLAIM_HTML = """
{% extends "base.html" %}
{% block content %}
  <div class="card">
    <h2>Claim Item #{{ item.id }} — {{ item.title }}</h2>
    <p class="muted">{{ item.category or 'Uncategorized' }} • Found at {{ item.location_found or 'Unknown' }}</p>
    <p class="muted">Given to: {{ item.teacher_name or 'Not specified' }}{{ ' (' + item.teacher_contact + ')' if item.teacher_contact else '' }}</p>
    {% if item.image_paths %}
      <div class="row">{% for p in item.image_paths.split(",") if p %}
        <img class="thumb" src="{{ url_for('uploaded_file', filename=p) }}" alt="item">
      {% endfor %}</div>
    {% endif %}
  </div>

  <form class="card" method="post" enctype="multipart/form-data">
    <h3>Prove Ownership</h3>
    <div class="grid grid2">
      <div>
        <label>Your Name *</label>
        <input name="claimant_name" required>
      </div>
      <div>
        <label>Email</label>
        <input name="claimant_email" type="email">
      </div>
    </div>

    <label>Describe proof *</label>
    <textarea name="ownership_proof_text" rows="4" placeholder="Unique marks, last known contents, serial no., lock screen wallpaper, etc." required></textarea>

    <label>Upload proof (optional: receipt/photo/ID — PDF/JPG/PNG)</label>
    <input type="file" name="proof_file" accept=".pdf,image/*">

    <div style="margin-top:12px;">
      <button type="submit">Submit Claim</button>
      <a href="{{ url_for('home') }}"><button type="button" class="secondary">Cancel</button></a>
    </div>
    <p class="muted" style="margin-top:8px;">The teacher listed above will verify your claim against the finder’s note and your proof before release.</p>
  </form>
{% endblock %}
"""

# ---- Routes ----
@app.route("/")
def home():
    conn = get_db()
    items = conn.execute("SELECT * FROM items WHERE is_claimed=0 ORDER BY date_found DESC LIMIT 8").fetchall()
    conn.close()
    return render_template_string(HOME_HTML, items=items)

@app.route("/report-found", methods=["GET","POST"])
def report_found():
    if request.method == "POST":
        title = request.form.get("title","").strip()
        if not title:
            flash("Title is required.")
            return redirect(url_for("report_found"))

        category = request.form.get("category","").strip()
        location_found = request.form.get("location_found","").strip()
        teacher_name = request.form.get("teacher_name","").strip()
        teacher_contact = request.form.get("teacher_contact","").strip()
        description = request.form.get("description","").strip()

        images = request.files.getlist("images")
        image_names = save_files(images, UPLOAD_DIR, ALLOWED_IMG)
        image_paths = ",".join(image_names[:4])

        conn = get_db()
        conn.execute(
            """INSERT INTO items (title, category, description, location_found, teacher_name, teacher_contact, image_paths)
               VALUES (?,?,?,?,?,?,?)""",
            (title, category, description, location_found, teacher_name, teacher_contact, image_paths)
        )
        conn.commit()
        conn.close()
        flash("Thanks! Your found item was recorded.")
        return redirect(url_for("home"))

    return render_template_string(REPORT_HTML)

@app.route("/search")
def search():
    q = request.args.get("q", "")
    q = q.strip()
    results, suggestions = (search_items(q) if q else ([], []))
    return render_template_string(SEARCH_HTML, q=(q or None), results=results, suggestions=suggestions)
@app.route("/claim/<int:item_id>", methods=["GET","POST"])
def claim(item_id):
    conn = get_db()
    item = conn.execute("SELECT * FROM items WHERE id=?", (item_id,)).fetchone()
    conn.close()
    if not item:
        flash("Item not found.")
        return redirect(url_for("home"))

    if request.method == "POST":
        claimant_name = request.form.get("claimant_name","").strip()
        claimant_email = request.form.get("claimant_email","").strip()
        proof_text = request.form.get("ownership_proof_text","").strip()
        if not claimant_name or not proof_text:
            flash("Name and proof description are required.")
            return redirect(url_for("claim", item_id=item_id))

        proof_file = request.files.get("proof_file")
        saved_file = ""
        if proof_file and proof_file.filename:
            if allowed_file(proof_file.filename, ALLOWED_DOC):
                fname = datetime.now().strftime("%Y%m%d%H%M%S%f") + "_" + secure_filename(proof_file.filename)
                proof_file.save(os.path.join(PROOF_DIR, fname))
                saved_file = fname
            else:
                flash("Unsupported proof file type.")
                return redirect(url_for("claim", item_id=item_id))

        conn = get_db()
        conn.execute(
            """INSERT INTO claims (item_id, claimant_name, claimant_email, ownership_proof_text, ownership_proof_file)
               VALUES (?,?,?,?,?)""",
            (item_id, claimant_name, claimant_email, proof_text, saved_file)
        )
        conn.commit()
        conn.close()
        flash("Claim submitted! The teacher will verify your proof before release.")
        return redirect(url_for("home"))

    return render_template_string(CLAIM_HTML, item=item)

@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_DIR, filename)

 

# The magic to allow {% extends "base.html" %} with inline string:
from jinja2 import DictLoader
app.jinja_loader = DictLoader({
    "base.html": BASE_HTML
})

if __name__ == "__main__":
    app.run(debug=True)