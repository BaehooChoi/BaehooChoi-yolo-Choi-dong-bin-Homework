# 로컬 YOLO 웹 서비스: 박스·마스크와 conf 비교

사진 한 장을 내 컴퓨터(CPU)에서 YOLO26 모델 두 개로 분석하고, 신뢰도 기준(`conf`) 0.25와 0.50의 결과를 나란히 비교하는 웹 서비스입니다. 이 저장소에는 실행 코드와 실행 결과 1회분이 들어 있습니다.

| 모델 | 하는 일 |
|---|---|
| `yolo26n.pt` | 물체의 박스, 클래스, 점수 |
| `yolo26n-seg.pt` | 박스, 클래스, 점수와 물체 모양 마스크 |

공통 설정: `imgsz=640`, `device=cpu`, `conf=0.25 / 0.50`

## 실행 결과

| | conf 0.25 | conf 0.50 |
|---|---|---|
| yolo26n | ![yolo26n conf 0.25](outputs/yolo/20261229_220742_492/detect_conf0.25.jpg) | ![yolo26n conf 0.50](outputs/yolo/20261229_220742_492/detect_conf0.50.jpg) |
| yolo26n-seg | ![yolo26n-seg conf 0.25](outputs/yolo/20261229_220742_492/segment_conf0.25.jpg) | ![yolo26n-seg conf 0.50](outputs/yolo/20261229_220742_492/segment_conf0.50.jpg) |

| 모델 | conf | 찾은 물체 | 점수 | 박스 (x1, y1, x2, y2) | 추론 시간 |
|---|---|---|---|---|---|
| yolo26n | 0.25 | person 1개 | 0.857 | 0, 39, 638, 555 | 0.241초 |
| yolo26n | 0.50 | person 1개 | 0.857 | 0, 39, 638, 555 | 0.059초 |
| yolo26n-seg | 0.25 | person 1개 | 0.762 | 0, 37, 635, 567 | 0.123초 |
| yolo26n-seg | 0.50 | person 1개 | 0.762 | 0, 37, 635, 567 | 0.078초 |

`conf`는 이 값보다 점수가 낮은 결과를 버리는 기준입니다. 이 사진에서는 찾은 사람의 점수가 두 모델 모두 0.50보다 높아서 두 기준의 결과가 같습니다.

## 저장되는 파일

사진을 올릴 때마다 `outputs/yolo/<실행시각>/` 폴더가 생깁니다.

| 파일 | 내용 |
|---|---|
| `input.jpeg` | 입력 사진 원본 (확장자는 사진 형식에 따라 다름) |
| `detect_conf*.jpg`, `segment_conf*.jpg` | 박스와 마스크를 그린 결과 이미지 |
| `detect_conf*.json`, `segment_conf*.json` | 클래스, 점수, 박스 좌표(픽셀) |
| `masks/segment_conf*/*.png` | 물체별 마스크 (흰색이 물체) |
| `code/` | 실행한 코드 사본 |
| `manifest.json` | 입력 파일, 모델 해시, 패키지 버전, 실행 위치, 설정 |

## 실행 방법

Windows PowerShell, Python 3.13에서 확인했습니다. 모델 파일은 저장소에 없으므로 `code` 폴더 안의 `models` 폴더에 내려받습니다.

```powershell
git clone https://github.com/BaehooChoi/BaehooChoi-yolo-Choi-dong-bin-Homework.git
cd BaehooChoi-yolo-Choi-dong-bin-Homework/outputs/yolo/20261229_220742_492/code

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

mkdir models
curl.exe -L -o models/yolo26n.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt
curl.exe -L -o models/yolo26n-seg.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.pt

.\.venv\Scripts\python.exe app.py
```

브라우저에서 http://127.0.0.1:8000 을 열고 사진(JPG, PNG, WEBP, 최대 30MB)을 올립니다.

## 사용한 버전

Python 3.13.7, ultralytics 8.4.265, torch 2.16.0 (CPU), Flask 3.1.3. 전체 목록은 [manifest.json](outputs/yolo/20261229_220742_492/manifest.json)에 있습니다.
