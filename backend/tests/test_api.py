from app.main import app
from tests.conftest import make_det


def _inspect(client, image_bytes, **form):
    return client.post("/api/v1/inspect", files={"file": ("part.png", image_bytes, "image/png")}, data=form)


def test_health(client):
    assert client.get("/api/v1/health").json()["status"] == "ok"


def test_inspect_conforme_and_history(client, image_bytes):
    app.state.pipeline.detections = []
    r = _inspect(client, image_bytes, part_type="capot", part_reference="REF-001", operator="op1")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["verdict"] == "CONFORME"
    assert body["decision"]["reasons"]
    assert set(body["images"]) >= {"original", "overlay", "heatmap"}

    img = client.get(body["images"]["overlay"])
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"

    pdf = client.get(body["report_url"])
    assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"

    lst = client.get("/api/v1/inspections", params={"part_type": "capot"}).json()
    assert lst["total"] >= 1 and lst["items"][0]["id"] == body["id"]


def test_inspect_rejected_with_defects(client, image_bytes):
    app.state.pipeline.detections = [make_det("crack", 0.92, 120)]
    body = _inspect(client, image_bytes, part_type="portiere").json()
    assert body["verdict"] == "NON_CONFORME"
    assert body["num_defects"] == 1 and body["detections"][0]["class_name"] == "crack"
    pdf = client.get(body["report_url"])
    assert pdf.content[:4] == b"%PDF"

    lst = client.get("/api/v1/inspections", params={"defect_class": "crack"}).json()
    assert any(i["id"] == body["id"] for i in lst["items"])


def test_manual_review_and_operator_override(client, image_bytes):
    app.state.pipeline.detections = [make_det("dent", 0.5, 10)]
    body = _inspect(client, image_bytes).json()
    assert body["verdict"] == "MANUAL_REVIEW"
    r = client.patch(f"/api/v1/inspections/{body['id']}/review",
                     json={"review_status": "CONFORME", "review_comment": "Reflet, pas un défaut"})
    assert r.status_code == 200 and r.json()["review_status"] == "CONFORME"


def test_statistics(client, image_bytes):
    app.state.pipeline.detections = [make_det("scratch", 0.9, 9999)]
    _inspect(client, image_bytes)
    s = client.get("/api/v1/statistics").json()
    assert s["total_inspections"] >= 1
    assert abs(s["rejection_rate"] + s["manual_review_rate"] + s["conformity_rate"] - 1) < 1e-3
    assert s["defect_distribution"]["scratch"] >= 1
    assert s["daily"]


def test_segment_and_explain(client, image_bytes):
    app.state.pipeline.detections = [make_det("dent", 0.8, 50)]
    r = client.post("/api/v1/segment?with_overlay=true", files={"file": ("p.png", image_bytes, "image/png")})
    assert r.status_code == 200
    assert r.json()["detections"][0]["class_name"] == "dent"
    assert r.json()["overlay"].startswith("data:image/jpeg;base64,")

    r = client.post("/api/v1/explain?method=gradcam", files={"file": ("p.png", image_bytes, "image/png")})
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert r.headers["x-xai-method"] == "gradcam"


def test_invalid_image_is_rejected(client):
    r = client.post("/api/v1/inspect", files={"file": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 422


def test_delete(client, image_bytes):
    app.state.pipeline.detections = []
    body = _inspect(client, image_bytes).json()
    assert client.delete(f"/api/v1/inspections/{body['id']}").status_code == 204
    assert client.get(f"/api/v1/inspections/{body['id']}").status_code == 404
