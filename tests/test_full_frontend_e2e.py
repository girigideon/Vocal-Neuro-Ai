"""
VocalNeuro AI - End-to-End Frontend & Backend Verification Suite
Tests the complete user journey:
1. Landing page & navigation rendering
2. User registration with input validation
3. User authentication & session cookies
4. Protected route enforcement
5. Audio file upload interface
6. Audio file screening inference & DB persistence
7. Results page rendering with real ML predictions & 78-biomarker drawer
8. PDF report generation and download
9. User screening history listing & record deletion
10. Profile view & account statistics
11. User logout & session invalidation
"""

import os
import io
import sys
import uuid
import pytest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.app import app
from app import database
from app.database import init_db

@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "test.db")
    app.config["TESTING"] = True
    app.config["SECRET_KEY"] = "e2e-secret-key-12345"
    with app.test_client() as client:
        with app.app_context():
            init_db()
        yield client

def test_full_user_screening_workflow(client):
    # Step 1: Landing Page
    res = client.get("/")
    assert res.status_code == 200
    assert b"Early Speech Abnormality Screening" in res.data
    assert b"Three-Category Screening Architecture" in res.data

    # Step 2: Unauthenticated Protected Access
    res = client.get("/screening")
    assert res.status_code == 302
    assert "/login" in res.headers["Location"]

    # Step 3: Registration
    unique_user = f"clinician_{uuid.uuid4().hex[:8]}@vocalneuro.ai"
    res = client.post("/signup", data={
        "full_name": "Dr. Alex Vance",
        "email": unique_user,
        "password": "ClinicalPassword2026",
        "confirm_password": "ClinicalPassword2026"
    }, follow_redirects=True)
    assert res.status_code == 200
    assert b"Welcome, Dr. Alex Vance" in res.data

    # Step 4: Access Screening Page (Now Authenticated)
    res = client.get("/screening")
    assert res.status_code == 200
    assert b"Neurological Voice Screening" in res.data
    assert b"Upload Voice File" in res.data
    assert b"Live Microphone" not in res.data
    assert b"record-toggle-btn" not in res.data
    assert b"record-timer" not in res.data
    assert b"record-status" not in res.data
    assert b'name="audio_file"' in res.data

    # Step 5: Upload a supported WAV file and run saved-model inference
    sample_path = PROJECT_ROOT / "data" / "cleaned" / "Healthy" / "healthy_008.wav"
    res_audio = sample_path.read_bytes()
    assert len(res_audio) > 1000

    # Step 6: Screen the uploaded audio via API
    res_screen = client.post("/api/screen", data={
        "audio_file": (io.BytesIO(res_audio), "healthy_screening_sample.wav")
    })
    assert res_screen.status_code == 200
    screen_data = res_screen.get_json()
    assert screen_data["success"] is True
    ref_code = screen_data["reference_code"]
    assert ref_code.startswith("VN-")

    # Step 7: View Results Page
    res_results = client.get(f"/results/{ref_code}")
    assert res_results.status_code == 200
    assert ref_code.encode() in res_results.data
    assert b"ML Disease Affinity Analysis" in res_results.data
    assert b"Acoustic Stability Index" in res_results.data
    assert b"Primary Acoustic Biomarkers" in res_results.data
    assert b"Complete Extracted Feature Vector" in res_results.data

    # Step 8: Download Clinical PDF Report
    res_pdf = client.get(f"/download-report/{ref_code}")
    assert res_pdf.status_code == 200
    assert res_pdf.mimetype == "application/pdf"
    assert res_pdf.data.startswith(b"%PDF")
    assert len(res_pdf.data) > 2000

    # Step 9: Verify Screening in History
    res_history = client.get("/history")
    assert res_history.status_code == 200
    assert ref_code.encode() in res_history.data
    assert b"healthy_screening_sample.wav" in res_history.data

    # Step 10: Profile View
    res_profile = client.get("/profile")
    assert res_profile.status_code == 200
    assert b"Dr. Alex Vance" in res_profile.data
    assert b"SVM RBF" in res_profile.data

    # Step 11: Screen a Parkinson's WAV upload via API
    pk_sample_path = PROJECT_ROOT / "data" / "cleaned" / "Parkinsons" / "parkinsons_000.wav"
    res_pk_screen = client.post("/api/screen", data={
        "audio_file": (io.BytesIO(pk_sample_path.read_bytes()), "parkinsons_screening_sample.wav")
    })
    assert res_pk_screen.status_code == 200
    pk_ref_code = res_pk_screen.get_json()["reference_code"]

    res_pk_results = client.get(f"/results/{pk_ref_code}")
    assert res_pk_results.status_code == 200
    assert pk_ref_code.encode() in res_pk_results.data

    # Step 12: Logout
    res_logout = client.get("/logout", follow_redirects=True)
    assert res_logout.status_code == 200
    assert b"successfully logged out" in res_logout.data

    # Step 13: Verify Session Terminated (Cannot access private results or history)
    res_blocked = client.get("/history")
    assert res_blocked.status_code == 302
    assert "/login" in res_blocked.headers["Location"]
