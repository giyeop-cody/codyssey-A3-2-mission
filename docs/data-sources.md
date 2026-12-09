# A3-2 공개 데이터셋 활용 계획

## 권장 순서

1. **Hugging Face MOT17**: 첫 실측용. 단일 카메라 보행자 다중 객체 추적이며 이미지 시퀀스와 ID annotation을 사용한다. 2~3개 시퀀스만 내려받아 개발한다.
2. **MOTChallenge MOT17**: 공식 평가 형식으로 최종 비교. `gt/gt.txt`가 있어 ID Switch·추적 실패 측정에 적합하다.
3. **Kaggle**: 사용 권한이 있는 계정에서 `MOT17`, `MOT20`, `VisDrone` 검색 후 동일한 MOT 포맷으로 변환한다. Kaggle 복제본은 원 출처와 라이선스를 반드시 기록한다.
4. **VisDrone**: 드론 시점·작은 객체·가림이 강한 일반화 테스트용. 기본 구현이 안정화된 뒤 선택한다.
5. **ImageNet/ImageNet 계열 이미지셋**: 정지 이미지 분류·특징 사전학습에는 유용하지만 영상의 frame-to-frame ID annotation이 없어 A3-2의 주 평가 데이터로는 사용하지 않는다. 특정 물체 재인식 reference image를 준비하는 보조 데이터로만 사용한다.

## 저장 규칙

원본 영상·이미지·annotation은 Git에 커밋하지 않는다. `data/`는 `.gitignore` 처리하고, 아래만 추적한다.

- 다운로드 명령 또는 URL
- 데이터셋 버전·라이선스·취득일
- 시퀀스 선택 기준
- 변환 스크립트와 생성된 `reports/dataset-manifest.json`

## MOT 형식

```text
<frame>,<track_id>,<x>,<y>,<width>,<height>,<confidence>,<class>,<visibility>
```

우리 내부 형식은 다음 컬럼으로 통일한다.

```text
frame,truth_id,x1,y1,x2,y2
```

## 재현 예시

```bash
# Hugging Face Hub CLI는 인증 토큰을 코드에 넣지 않는다.
python -m pip install -r requirements.txt
huggingface-cli download Morrison1025/MOT17 --repo-type dataset --local-dir data/external/MOT17
python scripts/convert_mot.py --root data/external/MOT17 --out data/mot17.csv
python -m src.batch --input data/external/MOT17/train/MOT17-04/img1 --report reports/mot17-04.json
```

모든 측정은 이 공개 데이터셋으로만 한다. 내려받기: `python scripts/fetch_mot17.py`, `python scripts/evaluate_benchmark.py`.
