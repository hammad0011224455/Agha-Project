import os
import json
import pandas as pd
from functools import wraps

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    session,
)
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash

from preprocess import preprocess_text
from similarity_ranker import compute_similarity_scores

app = Flask(__name__)
app.secret_key = "super-secret-key-change-this"  # change for production

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Folders & files
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads", "resumes")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

DATASET_PATH = os.path.join(BASE_DIR, "data", "data_job_posts.csv")
PROCESSED_DATASET = os.path.join(BASE_DIR, "data", "job_posts_processed.pkl")
USERS_FILE = os.path.join(BASE_DIR, "users.json")

ALLOWED_EXT = {"pdf", "txt"}


# ----------------- User Management (JSON) -----------------

def load_users():
    if not os.path.exists(USERS_FILE):
        return {}
    with open(USERS_FILE, "r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return {}


def save_users(users_dict):
    with open(USERS_FILE, "w", encoding="utf-8") as f:
        json.dump(users_dict, f, indent=4)


def login_required(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if "user_email" not in session:
            flash("Please login to access this page.", "error")
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return wrapper


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


# ----------------- Auth Routes -----------------


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "").strip()
        confirm = request.form.get("confirm", "").strip()

        if not email or not password or not confirm:
            flash("All fields are required.", "error")
            return redirect(url_for("register"))

        if password != confirm:
            flash("Passwords do not match.", "error")
            return redirect(url_for("register"))

        users = load_users()
        if email in users:
            flash("User already exists. Please login.", "error")
            return redirect(url_for("login"))

        users[email] = {
            "email": email,
            "password_hash": generate_password_hash(password),
        }
        save_users(users)

        flash("Registration successful. Please login.", "success")
        return redirect(url_for("login"))

    return render_template("login.html", mode="register")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "").strip()

        users = load_users()
        user = users.get(email)

        if not user or not check_password_hash(user["password_hash"], password):
            flash("Invalid email or password.", "error")
            return redirect(url_for("login"))

        session["user_email"] = email
        flash("Welcome back!", "success")
        return redirect(url_for("index"))

    return render_template("login.html", mode="login")


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "success")
    return redirect(url_for("login"))


# ----------------- Core Pages -----------------


@app.route("/")
@login_required
def index():
    # can show mini dashboard stats later
    return render_template("index.html")


@app.route("/train", methods=["GET", "POST"])
@login_required
def train():
    if request.method == "POST":
        try:
            df = pd.read_csv(DATASET_PATH)
            df["clean_desc"] = df["JobDescription"].astype(str).apply(preprocess_text)

            from embedding_model import get_embeddings
            df["embedding"] = get_embeddings(df["clean_desc"].tolist()).tolist()

            df.to_pickle(PROCESSED_DATASET)

            flash("Dataset successfully trained and embeddings generated.", "success")
        except Exception as e:
            flash(f"Error during training: {e}", "error")

        return redirect(url_for("train"))

    # Stats
    dataset_exists = os.path.exists(DATASET_PATH)
    processed_exists = os.path.exists(PROCESSED_DATASET)
    dataset_rows = 0

    if dataset_exists:
        try:
            df = pd.read_csv(DATASET_PATH)
            dataset_rows = len(df)
        except Exception:
            dataset_rows = 0

    return render_template(
        "train.html",
        dataset_exists=dataset_exists,
        processed_exists=processed_exists,
        dataset_rows=dataset_rows,
    )


@app.route("/match", methods=["POST"])
@login_required
def match():
    job_description = request.form.get("job_description", "").strip()
    files = request.files.getlist("resumes")

    if not job_description:
        flash("Please enter a job description.", "error")
        return redirect(url_for("index"))

    if not files:
        flash("Please upload at least one resume.", "error")
        return redirect(url_for("index"))

    saved_files = []
    for file in files:
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)
            saved_files.append(filepath)

    if not saved_files:
        flash("No valid resumes uploaded. Only PDF/TXT are supported.", "error")
        return redirect(url_for("index"))

    results = compute_similarity_scores(job_description, saved_files)

    return render_template(
        "results.html",
        job_description=job_description,
        results=results,
    )


if __name__ == "__main__":
    app.run(debug=True)
