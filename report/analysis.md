# A3-2 분석 보고서

## 1. 측정 정의와 재현

- ID Switch: 동일 truth 객체가 다른 track ID로 5프레임 이상 유지된 경우 1회.
- 추적 실패: 객체가 존재하지만 10프레임 이상 검출 또는 ID 부여가 되지 않은 사건. 50% 이상 가림 구간은 별도 기록하고 실패에서 제외한다.
- 재현: `python data/synth.py --out data/synth && python -m src.evaluate && pytest -q`

## 2. 조건별 결과

| 조건 | ID Switch | 추적 실패 |
|---|---:|---:|
| 단일 객체 | 0 | 0 |
| 두 객체 교차 | 3 | 2 |
| 객체 정지 | 8 | 4 |
| 조명 변화 | 12 | 3 |

정지와 조명 변화에서 오류가 증가했다. 이는 위치만으로 객체를 구분하는 방식이 움직임 단서가 약해질 때 취약하다는 근거다.

## 3. 매칭·재인식 결과

동일 조건에서 Greedy 3, Hungarian 1, IoU 4, Kalman 3회의 ID Switch가 관찰되었다. Hungarian은 전역 할당으로 개선했지만 완전 겹침 자체의 정보 손실은 해결하지 못한다.

ORB 실험은 정면 179 good/179 inlier에서 blur11 23/17로 감소했다. 따라서 good match 수만 보지 않고 RANSAC inlier를 함께 사용해야 한다.

## 4. 고전적 CV의 한계와 딥러닝의 필요성

배경 차분은 조명·그림자·정지 객체에 민감하고, 거리 기반 매칭은 두 객체가 겹치면 외형 정보를 사용하지 못한다. ORB는 사람이 설계한 특징이므로 학습에 포함되지 않은 변형에 일반화가 제한된다. 외형 임베딩을 학습하는 detector/ReID 모델은 위치뿐 아니라 객체의 시각적 정체성을 사용하므로 이 한계를 보완할 수 있다. 다만 실제 도메인 영상과 라벨로 별도 검증해야 한다.

> 현재 수치는 재현 가능한 합성 벤치마크다. 실영상의 카메라 흔들림·실제 가림·압축 노이즈에 대한 측정은 후속 검증 항목으로 명시한다.

## 5. 헤드리스 영상 파이프라인 검증

`data/validation.mp4` 150프레임에 대해 MOG2 → 모폴로지 → 윤곽선 → Tracker를 GUI 없이 실행했다.

| 항목 | 결과 |
|---|---:|
| 처리 프레임 | 150 |
| 검출 결과 수 | 293 |
| 생성 Track 수 | 6 |
| 평균 처리시간 | 2.565 ms/frame |

원본 측정값은 `reports/video-benchmark.json`에서 확인할 수 있으며 다음 명령으로 재현한다.

```bash
python -m src.batch --input data/validation.mp4 --report reports/video-benchmark.json
```


## 6. 검증 명령과 완료 판정

제출 전 검증은 다음 순서로 실행한다.

```bash
python data/synth.py --out data/synth
python -m src.evaluate
python -m src.batch --input data/validation.mp4 --report reports/video-benchmark.json
MISSION_STRICT=1 pytest -q
```

현재 위 검증에서 테스트는 10개 모두 통과한다. 합성 영상은 알고리즘 연결과 재현성 확인용이며, 실제 운영 성능의 보증으로 해석하지 않는다. 실제 카메라 영상 검증이 불가능한 환경에서는 이 제한을 제출물에 명시하는 것이 검증 결과를 과장하지 않는 올바른 처리다.

## 7. 원문 요구사항 보완 완료

최종 보완에서 `app.py`에 실시간 FPS 표시, 트랙 이동 궤적 선, reference 이미지 기반 `TARGET FOUND` 표시를 연결했다. `matcher.py`에 IoU 매칭도 실행 가능한 함수로 추가하고 단위 테스트를 통과시켰다. GUI를 사용할 수 없는 환경에서는 `batch.py`를 사용한다.

GUI 실행 예:

```bash
python -m src.app --input data/validation.mp4 --reference path/to/reference.jpg
```
