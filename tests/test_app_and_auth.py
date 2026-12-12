"""
Automated Integration Tests for Flask Application and Authentication
"""

import os
import io
import sys
import pytest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.app import app
from app import database
from app.database import create_user, init_db, save_screening

@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "test.db")
    app.config["TESTING"] = True
    app.config["SECRET_KEY"] = "test-secret-key-12345"
    with app.test_client() as client:
        with app.app_context():
            init_db()
        yield client

def test_health_check_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "healthy"
    assert data["model_name"] == "SVM_RBF"
    assert data["features_count"] == 78

def test_landing_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"VocalNeuro" in response.data

def test_auth_workflow_and_protected_routes(client):
    import uuid
    # 1. Unauthenticated access to /screening should redirect to login
    res = client.get("/screening")
    assert res.status_code == 302
    assert "/login" in res.headers["Location"]

    # 2. Signup a new user
    user_email = f"tester_{uuid.uuid4().hex[:8]}@vocalneuro.ai"
    res = client.post("/signup", data={
        "full_name": "Dr. Test User",
        "email": user_email,
        "password": "valid_password_123",
        "confirm_password": "valid_password_123"
    }, follow_redirects=True)
    assert res.status_code == 200
    assert b"Welcome, Dr. Test User" in res.data

    # 3. Access screening page now authenticated
    res = client.get("/screening")
    assert res.status_code == 200
    assert b"Neurological Voice Screening" in res.data

    # 4. Duplicate signup rejection
    res = client.post("/signup", data={
        "full_name": "Duplicate Tester",
        "email": user_email,
        "password": "valid_password_123",
        "confirm_password": "valid_password_123"
    }, follow_redirects=True)
    assert b"already exists" in res.data

    # 5. Logout
    res = client.get("/logout", follow_redirects=True)
    assert res.status_code == 200

    # 6. Login with incorrect password
    res = client.post("/login", data={
        "email": user_email,
        "password": "WRONG_password"
    }, follow_redirects=True)
    assert b"Invalid email or password" in res.data

    # 7. Login with correct password
    res = client.post("/login", data={
        "email": user_email,
        "password": "valid_password_123"
    }, follow_redirects=True)
    assert res.status_code == 200
    assert b"Welcome back, Dr. Test User" in res.data

def test_login_rejects_external_redirect(client):
    import uuid
    user_email = f"redirect_{uuid.uuid4().hex[:8]}@vocalneuro.ai"
    client.post("/signup", data={
        "full_name": "Redirect Tester",
        "email": user_email,
        "password": "valid_password_123",
        "confirm_password": "valid_password_123"
    })
    client.get("/logout")

    response = client.post(
        "/login?next=https://example.com",
        data={"email": user_email, "password": "valid_password_123"},
    )
    assert response.status_code == 302
    assert response.headers["Location"].endswith("/screening")

def test_upload_rejects_unsupported_extension_even_with_audio_mimetype(client):
    import uuid
    client.post("/signup", data={
        "full_name": "Upload Tester",
        "email": f"upload_{uuid.uuid4().hex[:8]}@vocalneuro.ai",
        "password": "valid_password_123",
        "confirm_password": "valid_password_123"
    })

    response = client.post("/api/screen", data={
        "audio_file": (io.BytesIO(b"not audio"), "payload.exe", "audio/wav")
    })
    assert response.status_code == 400
    assert response.get_json()["success"] is False
    assert "Unsupported audio format" in response.get_json()["error"]

def test_upload_rejects_corrupt_and_oversized_audio(client, monkeypatch):
    import uuid
    client.post("/signup", data={
        "full_name": "Invalid Upload Tester",
        "email": f"invalid_upload_{uuid.uuid4().hex[:8]}@vocalneuro.ai",
        "password": "valid_password_123",
        "confirm_password": "valid_password_123"
    })

    corrupt_response = client.post("/api/screen", data={
        "audio_file": (io.BytesIO(b"not a wave file"), "corrupt.wav", "audio/wav")
    })
    assert corrupt_response.status_code == 422
    assert corrupt_response.get_json()["success"] is False

    monkeypatch.setitem(app.config, "MAX_CONTENT_LENGTH", 8)
    oversized_response = client.post("/api/screen", data={
        "audio_file": (io.BytesIO(b"0123456789"), "large.wav", "audio/wav")
    })
    assert oversized_response.status_code == 413
    assert "8 bytes size limit" in oversized_response.get_json()["error"]

def test_screening_records_and_reports_are_user_scoped(client):
    owner_id = create_user("Owner", "owner@example.test", "valid_password_123")
    other_id = create_user("Other", "other@example.test", "valid_password_123")
    result = {
        "category_id": 1,
        "category_title": "Class 1 — Stable Voice Pattern",
        "category_badge": "stable",
        "summary_statement": "Test record",
        "model_prediction": {},
        "acoustic_stability": {},
        "audio_quality": {},
        "all_features": {},
        "top_biomarkers": [],
    }
    reference = save_screening(owner_id, "sample.wav", result)

    with client.session_transaction() as session:
        session["user_id"] = other_id
        session["user_name"] = "Other"
        session["user_email"] = "other@example.test"

    response = client.get(f"/results/{reference}")
    assert response.status_code == 302
    assert response.headers["Location"].endswith("/history")
    assert client.get(f"/download-report/{reference}").status_code == 404
    assert reference.encode() not in client.get("/history").data

def test_screening_upload_and_pdf_download(client):
    import uuid
    # Register/login user
    user_email = f"audio_tester_{uuid.uuid4().hex[:8]}@vocalneuro.ai"
    client.post("/signup", data={
        "full_name": "Audio Tester",
        "email": user_email,
        "password": "password_audio_123",
        "confirm_password": "password_audio_123"
    })

    # Test file upload with clean sample
    sample_path = PROJECT_ROOT / "data" / "cleaned" / "Healthy" / "healthy_000.wav"
    with open(sample_path, "rb") as f:
        audio_data = f.read()

    res = client.post("/api/screen", data={
        "audio_file": (io.BytesIO(audio_data), "test_sample.wav")
    })
    assert res.status_code == 200
    json_data = res.get_json()
    assert json_data["success"] is True
    ref_code = json_data["reference_code"]
    assert ref_code.startswith("VN-")

    # Access results page
    res_page = client.get(f"/results/{ref_code}")
    assert res_page.status_code == 200
    assert ref_code.encode() in res_page.data

    # Download generated clinical PDF report
    res_pdf = client.get(f"/download-report/{ref_code}")
    assert res_pdf.status_code == 200
    assert res_pdf.mimetype == "application/pdf"
    assert len(res_pdf.data) > 1000  # Non-empty PDF document
    assert res_pdf.data.startswith(b"%PDF")
