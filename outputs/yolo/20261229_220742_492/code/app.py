"""로컬 YOLO 웹 서비스: 사진 1장을 두 모델 x 두 conf 로 추론하고 outputs/yolo/ 에 저장한다.

실행: .venv/Scripts/python.exe app.py  ->  http://127.0.0.1:8000
"""
import hashlib
import io
import json
import os
import platform
import shutil
import sys
import threading
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# ultralytics 설정 파일을 C: 의 사용자 폴더 대신 프로젝트 안에 둔다 (import 전에 지정해야 함)
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))

import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError
from ultralytics import YOLO, settings

settings.update({"sync": False})  # 익명 사용 통계 전송 끄기

HOST, PORT = "127.0.0.1", 8000
OUT = ROOT / "outputs" / "yolo"
MODEL_FILES = {"detect": "yolo26n.pt", "segment": "yolo26n-seg.pt"}
CONFS = (0.25, 0.50)
# retina_masks: 마스크를 원본 사진 크기로 받는다
PREDICT = {"imgsz": 640, "device": "cpu", "retina_masks": True}
PACKAGES = ("ultralytics", "torch", "torchvision", "opencv-python", "numpy", "pillow", "flask")
CODE_FILES = ("app.py", "templates/index.html", "requirements.txt")

MODELS = {task: YOLO(ROOT / "models" / name) for task, name in MODEL_FILES.items()}
LOCK = threading.Lock()  # YOLO 객체는 스레드 안전하지 않다

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


MODEL_INFO = {
    task: {"file": f"models/{name}", "sha256": sha256((ROOT / "models" / name).read_bytes())}
    for task, name in MODEL_FILES.items()
}


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def infer(task: str, conf: float, bgr: np.ndarray, run: Path) -> dict:
    """한 모델, 한 conf 로 추론하고 결과 이미지 / 박스 JSON / 마스크를 저장한다."""
    started = time.perf_counter()
    result = MODELS[task].predict(bgr, conf=conf, verbose=False, **PREDICT)[0]
    seconds = round(time.perf_counter() - started, 3)

    key = f"{task}_conf{conf:.2f}"
    Image.fromarray(result.plot()[..., ::-1]).save(run / f"{key}.jpg", quality=92)

    if task == "segment":
        (run / "masks" / key).mkdir(parents=True)
    detections = []
    for i, box in enumerate(result.boxes):
        class_id = int(box.cls)
        item = {
            "id": i,
            "class_id": class_id,
            "class_name": result.names[class_id],
            "score": round(float(box.conf), 4),
            "box_xyxy": [round(v, 2) for v in box.xyxy[0].tolist()],
        }
        if task == "segment":
            mask = result.masks.data[i].cpu().numpy() > 0.5
            item["mask_file"] = f"masks/{key}/{i:03d}_{item['class_name'].replace(' ', '-')}.png"
            item["mask_pixels"] = int(mask.sum())
            Image.fromarray(mask.astype(np.uint8) * 255).save(run / item["mask_file"])
        detections.append(item)

    height, width = result.orig_shape
    data = {
        "model": MODEL_FILES[task], "task": task, "conf": conf, "imgsz": PREDICT["imgsz"],
        "device": PREDICT["device"], "image_width": width, "image_height": height,
        "box_format": "xyxy, 회전 보정된 사진의 픽셀 좌표", "seconds": seconds,
        "count": len(detections), "detections": detections,
    }
    write_json(run / f"{key}.json", data)
    return {**data, "key": key, "image_file": f"{key}.jpg", "json_file": f"{key}.json"}


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/predict")
def predict():
    upload = request.files.get("image")
    raw = upload.read() if upload else b""
    if not raw:
        return jsonify(error="사진 파일을 선택해 주세요."), 400
    try:
        source = Image.open(io.BytesIO(raw))
        fmt = source.format
        image = ImageOps.exif_transpose(source).convert("RGB")  # 휴대폰 사진 회전 보정
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return jsonify(error="열 수 없는 파일입니다. JPG, PNG, WEBP 사진을 올려 주세요."), 400
    bgr = np.ascontiguousarray(np.asarray(image)[..., ::-1])

    with LOCK:
        now = datetime.now().astimezone()
        run_id = now.strftime("%Y%m%d_%H%M%S_%f")[:-3]
        run = OUT / run_id
        run.mkdir(parents=True)
        input_name = f"input.{fmt.lower()}"
        (run / input_name).write_bytes(raw)
        results = [infer(task, conf, bgr, run) for task in MODEL_FILES for conf in CONFS]
        for name in CODE_FILES:
            target = run / "code" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, target)

        manifest = {
            "run_id": run_id,
            "created_at": now.isoformat(timespec="seconds"),
            "run_dir": run.relative_to(ROOT).as_posix(),
            "input": {
                "original_name": upload.filename, "saved_as": input_name, "format": fmt,
                "bytes": len(raw), "sha256": sha256(raw),
                "width": image.width, "height": image.height,
            },
            "models": MODEL_INFO,
            "packages": {"python": platform.python_version(), **{p: version(p) for p in PACKAGES}},
            "execution": {
                "location": "local", "url": f"http://{HOST}:{PORT}", "host": platform.node(),
                "os": platform.platform(), "project_dir": str(ROOT), "python": sys.executable,
            },
            "settings": {**PREDICT, "conf": list(CONFS)},
            "outputs": [
                {"model": r["model"], "conf": r["conf"], "count": r["count"], "seconds": r["seconds"],
                 "image": r["image_file"], "boxes": r["json_file"],
                 "masks": [d["mask_file"] for d in r["detections"] if "mask_file" in d]}
                for r in results
            ],
            "code": [f"code/{name}" for name in CODE_FILES],
        }
        write_json(run / "manifest.json", manifest)
        write_json(OUT / "manifest.json", manifest)  # 가장 최근 실행의 사본
    return jsonify(manifest=manifest, results=results)


@app.get("/outputs/<path:name>")
def outputs(name):
    return send_from_directory(OUT, name)


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="파일이 30MB를 넘습니다."), 413


if __name__ == "__main__":
    print(f"YOLO 웹 서비스: http://{HOST}:{PORT}", flush=True)
    app.run(host=HOST, port=PORT, threaded=True)
