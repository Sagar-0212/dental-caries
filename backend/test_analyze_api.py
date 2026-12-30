"""
End-to-end verification tests for real MLUA PyTorch /api/analyze inference
and Git LFS pointer detection in verify_environment.py.
"""

from pathlib import Path
from fastapi.testclient import TestClient

from backend.main import app
from verify_environment import is_lfs_pointer


client = TestClient(app)


def test_health_reports_checkpoint_available():
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["model_checkpoint"] == "EXP-MLUA-003_E75_BEST.pth"
    assert data["production_threshold"] == 0.50
    assert data["checkpoint_available"] is True


def test_analyze_sample_radiograph_and_history_roundtrip():
    sample_path = Path("frontend/public/samples/opg_sample.png")
    assert sample_path.exists(), f"Missing sample radiograph: {sample_path}"

    with open(sample_path, "rb") as f:
        res = client.post(
            "/api/analyze",
            files={"file": ("opg_sample.png", f, "image/png")},
            data={"threshold": "0.50"},
        )

    assert res.status_code == 200, res.text
    payload = res.json()
    assert payload["id"].startswith("CA-")
    assert payload["filename"] == "opg_sample.png"
    assert payload["originalImageUrl"].startswith("data:image/png;base64,")
    assert payload["segmentationOverlayUrl"].startswith("data:image/png;base64,")
    assert payload["binaryMaskUrl"].startswith("data:image/png;base64,")
    assert payload["evaluationMetrics"]["benchmarkReference"].startswith("ResNet-34 + FPN MLUA")
    assert isinstance(payload["findings"], list)
    assert payload["inferenceTimeMs"] > 0

    for finding in payload["findings"]:
        assert len(finding["bbox"]) == 4
        assert finding["pixelArea"] >= 12
        assert 0.0 <= finding["confidence"] <= 1.0

    # Verify stored in backend history endpoint and reviewable
    hist_res = client.get(f"/api/history/{payload['id']}")
    assert hist_res.status_code == 200
    assert hist_res.json()["id"] == payload["id"]

    rev_res = client.post(
        f"/api/history/{payload['id']}/review",
        json={
            "doctorName": "Dr. Test",
            "reviewDate": "2026-12-30",
            "clinicalAssessment": "Requires further examination",
            "aiFindingAgreement": "Agree with AI finding",
            "recommendedFollowUp": "Clinical examination recommended",
        },
    )
    assert rev_res.status_code == 200
    assert rev_res.json()["clinicalReview"]["isVerified"] is True


def test_analyze_sample_placeholder_blob():
    res = client.post(
        "/api/analyze",
        files={"file": ("clinical_opg_panoramic_case01.png", b"sample-opg", "image/png")},
        data={"threshold": "0.50"},
    )
    assert res.status_code == 200
    assert res.json()["filename"] == "clinical_opg_panoramic_case01.png"


def test_lfs_pointer_detection(tmp_path):
    ptr = tmp_path / "EXP-MLUA-003_E75_BEST.pth"
    ptr.write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:cb52ed6ec6911fab7f0081588fb63a6f0bad0e37b61c37f0ba9bd293a6bcedfb\n"
        "size 370840935\n",
        encoding="utf-8",
    )
    assert is_lfs_pointer(ptr) is True

    real_file = tmp_path / "real.pth"
    real_file.write_bytes(b"\x80\x02dummyweights" * 200)
    assert is_lfs_pointer(real_file) is False
