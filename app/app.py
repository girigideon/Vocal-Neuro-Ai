"""
VocalNeuro AI - Flask Application Backend
Serves clinical AI web interface, user authentication,
secure audio uploads, real-time ML inference, history tracking,
and on-the-fly clinical PDF report generation.
"""

import os
import sys
import io
import re
import secrets
import logging
from pathlib import Path
from functools import wraps
from typing import Optional
from urllib.parse import urlsplit

from flask import (
    Flask, render_template, request, redirect, url_for,
    session, flash, jsonify, send_file, abort
)
from werkzeug.utils import secure_filename

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.database import (
    init_db, create_user, verify_user_login, get_user_by_id,
    save_screening, get_user_screenings, get_screening_by_reference,
    delete_user_screening
)
from src.predict import get_screening_engine
from src.report_generator import generate_pdf_report
from src.model_loader import ModelManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Initialize Application
app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", secrets.token_hex(32))
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB max upload
app.config["UPLOAD_EXTENSIONS"] = {".wav", ".mp3", ".ogg", ".flac", ".m4a"}


def _safe_next_url(target: Optional[str]) -> Optional[str]:
    if not target or "\\" in target:
        return None
    parsed = urlsplit(target)
    if parsed.scheme or parsed.netloc or not target.startswith("/") or target.startswith("//"):
        return None
    return target


def _get_allowed_audio_filename(filename: str) -> Optional[str]:
    safe_filename = secure_filename(filename)
    extension = os.path.splitext(safe_filename)[1].lower()
    if extension not in app.config["UPLOAD_EXTENSIONS"]:
        return None
    return safe_filename

# Ensure Database and Model Pipeline are ready on startup
init_db()
screening_engine = get_screening_engine()

# Authentication Decorator
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if "user_id" not in session:
            flash("Please sign in to access this page.", "warning")
            return redirect(url_for("login", next=request.full_path))
        return f(*args, **kwargs)
    return decorated_function

# Context Processor for current user
@app.context_processor
def inject_user():
    user = None
    if "user_id" in session:
        user = get_user_by_id(session["user_id"])
    return dict(current_user=user)

# -------------------------------------------------------------------------
# Public Routes
# -------------------------------------------------------------------------

@app.route("/")
def landing():
    """Project landing page introducing voice screening and acoustic biomarkers."""
    return render_template("landing.html")

@app.route("/health")
def health_check():
    """Health check endpoint verifying server status and model readiness."""
    try:
        mgr = ModelManager.get_instance()
        pipeline, feats, meta = mgr.load_artifacts()
        return jsonify({
            "status": "healthy",
            "server": "VocalNeuro AI Flask",
            "model_name": meta.get("model_name"),
            "model_version": meta.get("model_version"),
            "features_count": len(feats),
            "classes": meta.get("classes"),
            "database": "connected"
        }), 200
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return jsonify({
            "status": "unhealthy",
            "error": str(e)
        }), 500

# -------------------------------------------------------------------------
# Authentication Routes
# -------------------------------------------------------------------------

@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        # Validation
        if not full_name or not email or not password:
            flash("All fields are required.", "danger")
            return render_template("signup.html")

        if not re.match(r"[^@]+@[^@]+\.[^@]+", email):
            flash("Please provide a valid email address.", "danger")
            return render_template("signup.html")

        if len(password) < 6:
            flash("Password must be at least 6 characters long.", "danger")
            return render_template("signup.html")

        if password != confirm_password:
            flash("Passwords do not match.", "danger")
            return render_template("signup.html")

        user_id = create_user(full_name, email, password)
        if user_id is None:
            flash("An account with this email address already exists.", "danger")
            return render_template("signup.html")

        # Automatically log in new user
        session["user_id"] = user_id
        session["user_name"] = full_name
        session["user_email"] = email
        flash(f"Welcome, {full_name}! Your account has been created successfully.", "success")
        return redirect(url_for("screening_view"))

    return render_template("signup.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        user = verify_user_login(email, password)
        if user:
            session["user_id"] = user["id"]
            session["user_name"] = user["full_name"]
            session["user_email"] = user["email"]
            flash(f"Welcome back, {user['full_name']}!", "success")
            next_url = _safe_next_url(request.args.get("next"))
            return redirect(next_url or url_for("screening_view"))
        else:
            flash("Invalid email or password. Please try again.", "danger")

    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    flash("You have been successfully logged out.", "info")
    return redirect(url_for("landing"))

# -------------------------------------------------------------------------
# Screening & Inference Routes
# -------------------------------------------------------------------------

@app.route("/screening")
@login_required
def screening_view():
    """Audio file upload interface for screening."""
    return render_template("screening.html")

@app.route("/api/screen", methods=["POST"])
@login_required
def api_screen():
    """API endpoint receiving audio files or blobs, running inference, and saving results."""
    if "audio_file" not in request.files:
        return jsonify({"success": False, "error": "No audio file provided in request."}), 400

    file = request.files["audio_file"]
    if not file or file.filename == "":
        return jsonify({"success": False, "error": "Empty or missing file upload."}), 400

    filename = _get_allowed_audio_filename(file.filename)
    if filename is None:
        return jsonify({
            "success": False,
            "error": "Unsupported audio format. Supported formats: WAV, MP3, FLAC, OGG, M4A."
        }), 400

    try:
        # Read file bytes into memory buffer
        audio_bytes = file.read()
        if len(audio_bytes) == 0:
            return jsonify({"success": False, "error": "Uploaded audio file is empty (0 bytes)."}), 400

        # Execute end-to-end ML & acoustic screening pipeline
        result = screening_engine.predict_audio(audio_bytes)

        if not result["success"]:
            err_msg = result.get("status_message", "Screening inconclusive. Please provide a clear 3-second sustained vowel.")
            return jsonify({"success": False, "error": err_msg}), 422

        # Save record to database for current user
        ref_code = save_screening(
            user_id=session["user_id"],
            original_filename=filename,
            screening_res=result
        )

        return jsonify({
            "success": True,
            "reference_code": ref_code,
            "redirect_url": url_for("results_view", ref_code=ref_code)
        }), 200

    except Exception as e:
        logger.error(f"Inference error during screening: {e}", exc_info=True)
        return jsonify({
            "success": False,
            "error": "Acoustic signal processing error occurred. Please verify recording quality and retry."
        }), 500

@app.route("/screen-form", methods=["POST"])
@login_required
def screen_form():
    """Fallback standard HTML form upload route with redirect."""
    if "audio_file" not in request.files:
        flash("No audio file provided.", "danger")
        return redirect(url_for("screening_view"))

    file = request.files["audio_file"]
    if not file or file.filename == "":
        flash("Please select a valid audio file.", "danger")
        return redirect(url_for("screening_view"))

    filename = _get_allowed_audio_filename(file.filename)
    if filename is None:
        flash("Unsupported audio format. Please use WAV, MP3, FLAC, OGG, or M4A.", "danger")
        return redirect(url_for("screening_view"))
    try:
        audio_bytes = file.read()
        if not audio_bytes:
            flash("The uploaded audio file is empty.", "danger")
            return redirect(url_for("screening_view"))
        result = screening_engine.predict_audio(audio_bytes)
        if not result["success"]:
            flash(result.get("status_message", "Screening inconclusive."), "danger")
            return redirect(url_for("screening_view"))

        ref_code = save_screening(session["user_id"], filename, result)
        return redirect(url_for("results_view", ref_code=ref_code))
    except Exception as e:
        logger.error(f"Form screening error: {e}")
        flash("An error occurred during acoustic processing.", "danger")
        return redirect(url_for("screening_view"))

@app.route("/api/sample-audio/<sample_type>")
@login_required
def get_sample_audio(sample_type: str):
    """Provides sample audio for instant testing and demonstration."""
    if sample_type == "healthy":
        sample_path = PROJECT_ROOT / "data" / "cleaned" / "Healthy" / "healthy_000.wav"
        download_name = "sample_healthy_vowel.wav"
    elif sample_type == "parkinsons":
        sample_path = PROJECT_ROOT / "data" / "cleaned" / "Parkinsons" / "parkinsons_000.wav"
        download_name = "sample_parkinsons_vowel.wav"
    else:
        abort(404)

    if not sample_path.exists():
        abort(404)

    return send_file(sample_path, mimetype="audio/wav", as_attachment=False, download_name=download_name)

@app.route("/results/<ref_code>")
@login_required
def results_view(ref_code: str):
    """Renders comprehensive screening results for a specific reference code."""
    # Look up screening restricted to the logged-in user
    screening = get_screening_by_reference(ref_code, user_id=session["user_id"])
    if not screening:
        flash("Screening record not found or you do not have permission to view it.", "danger")
        return redirect(url_for("history_view"))

    return render_template("results.html", screening=screening)

@app.route("/download-report/<ref_code>")
@login_required
def download_report(ref_code: str):
    """Generates and serves a clinical PDF report for the authenticated user."""
    screening = get_screening_by_reference(ref_code, user_id=session["user_id"])
    if not screening:
        abort(404)

    pdf_bytes = generate_pdf_report(
        screening_data=screening,
        user_name=session.get("user_name", "Registered User"),
        user_email=session.get("user_email", "")
    )

    return send_file(
        io.BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f"VocalNeuro_Screening_{ref_code}.pdf"
    )

# -------------------------------------------------------------------------
# History & Profile Routes
# -------------------------------------------------------------------------

@app.route("/history")
@login_required
def history_view():
    """Displays user's private audit history of previous screenings."""
    screenings = get_user_screenings(session["user_id"])
    return render_template("history.html", screenings=screenings)

@app.route("/history/delete/<int:screening_id>", methods=["POST"])
@login_required
def delete_screening(screening_id: int):
    """Deletes a screening record owned by the authenticated user."""
    deleted = delete_user_screening(screening_id, user_id=session["user_id"])
    if deleted:
        flash("Screening record deleted successfully.", "success")
    else:
        flash("Could not delete record.", "danger")
    return redirect(url_for("history_view"))

@app.route("/profile")
@login_required
def profile_view():
    """Displays authenticated user account details and statistics."""
    user = get_user_by_id(session["user_id"])
    screenings = get_user_screenings(session["user_id"])
    return render_template("profile.html", user=user, screening_count=len(screenings))

# -------------------------------------------------------------------------
# Error Handlers
# -------------------------------------------------------------------------

@app.errorhandler(404)
def page_not_found(e):
    return render_template("landing.html"), 404

@app.errorhandler(413)
def request_entity_too_large(_error):
    limit_bytes = app.config["MAX_CONTENT_LENGTH"]
    limit = f"{limit_bytes / (1024 * 1024):g} MB" if limit_bytes >= 1024 * 1024 else f"{limit_bytes} bytes"
    message = f"Uploaded file exceeds the {limit} size limit."
    if request.path == url_for("api_screen"):
        return jsonify({"success": False, "error": message}), 413
    flash(message, "danger")
    return redirect(url_for("screening_view"))

@app.errorhandler(500)
def internal_server_error(e):
    return jsonify({"error": "An internal server error occurred."}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
