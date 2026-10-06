# A3-2 — 영상 속 움직임 추적 (미션 제출물)


<!-- codyssey-links:start -->
## 🔗 Codyssey 연결

| 항목 | 링크 |
|---|---|
| **과제** | **A3-2** — 영상 속 움직이는 사람·물건을 따라가며 표시해주기 · 심화(Advanced) 「AI/SW 심화」 · 컴퓨터 비전(CV) · 80h |
| 미션 원문 (정의서) | [`A3-2/a3-2-description.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A3-2/a3-2-description.md) · [`A3-2-mission.jpg`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A3-2/a3-2-mission.jpg) · [`meta.json`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A3-2/meta.json) |
| 이 과제 연결 카드 | [`A3-2/links.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A3-2/links.md) |
| 전체 연결 대장 | [`LINKS.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/LINKS.md) · 진행 현황 [`PROGRESS.md`](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/PROGRESS.md) · [원문 API URL 41개](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/codyssey-all-urls.md) |
| 과정 허브 | [codyssey-A-studylog-hub](https://github.com/giyeop-cody/codyssey-A-studylog-hub) `missions/A3-2/` · `repos/A3-2/` 서브모듈 |
| 통합 레포 | [codyssey](https://github.com/giyeop-cody/codyssey) → `A3-2/`(제출물) · `A3-2-studylog/`(학습기록) 서브모듈 |
| A→M 연결 | [codyssey-AI-Applied](https://github.com/giyeop-cody/codyssey-AI-Applied) '다음 단계 (M 과정 연결)' |
| 같은 과제의 다른 레포 | <sub>학습기록(스터디)</sub> [giyeop-cody/codyssey-A3-2-studylog](https://github.com/giyeop-cody/codyssey-A3-2-studylog) 🔒 |
| 같은 과목 다른 과제 | [A3-1](https://github.com/giyeop-cody/codyssey-taskmap/blob/main/A3-1/links.md) |

> 🔒 = 비공개 레포. 상태·pin 커밋은 연결 카드와 `PROGRESS.md` 에 있다. 이 표는 2026-09-27 기준이며 미션 원문 3종은 원본 데이터라 진행 상태를 쓰지 않는다.
<!-- codyssey-links:end -->

- 학습·계획·결정 기록: [codyssey-A3-2-studylog](https://github.com/giyeop-cody/codyssey-A3-2-studylog)
- 이 레포의 일정·게이트: [`docs/learning-map.md`](docs/learning-map.md) (hub에서 발췌·자동 생성)
- 과정 전체: [codyssey-A-studylog-hub](https://github.com/giyeop-cody/codyssey-A-studylog-hub)

## 실행

```bash
pip install -r requirements.txt
python -m pytest -q                 # 기본: 미구현 게이트는 skip
MISSION_STRICT=1 python -m pytest -q  # 제출 직전: skip도 실패로 본다
```

## 상태

- 태스크 13개 중 완료(☑) **0** · 진행(◐) **0** · 남은 것 **13**
- 게이트 3개 → `tests/test_gates.py` 가 1게이트 1함수다.

## 규칙

1. 리포트에 적는 숫자는 이 레포가 실행해 만든 파일에서만 복사한다.
2. 명세 최소치 미달은 감추지 않고 아래 표로 남긴다.
3. `git status`에 데이터(csv·원본 이미지)가 보이면 즉시 `.gitignore`로 보낸다.

## 갭 표 (명세 요구 vs 현재)

| 요구 | 현재 | 부족분 | 계획 |
|---|---|---|---|
| 전체 구현 | 핵심 모듈·합성 평가 완료 | 실영상·UI 수동 검증 미완료 | [`docs/implementation-plan.md`](docs/implementation-plan.md) 순서로 보강 |
| 학습·계획 기록 | studylog에 작성 | 구현과 실측 연결 필요 | studylog `docs/08-start-plan.md`와 세션별 로그 연결 |


## 헤드리스 영상 검증

GUI 없이 실제 비디오 입력 파이프라인을 검증하려면 다음을 실행한다.

```bash
python -m src.batch --input data/validation.mp4 --report reports/video-benchmark.json
```

150프레임 검증 영상에서 배경 차분·검출·Tracker 전체 파이프라인을 실행했으며, 측정값은 `reports/video-benchmark.json`에 기록한다. 이번 실행은 2.565 ms/frame이었다. 이 수치는 해당 샌드박스와 합성 영상 기준이며, 실서비스 FPS 보장은 별도 환경 측정이 필요하다.

## 과제 범위

이 레포는 A3-2의 **단일 영상·단일 CCTV 사람 검출과 추적 과제**를 구현한다. 임베딩·Re-ID와 지하철 다중 CCTV 구조는 학습 확장 문서와 소규모 실험 범위로만 다룬다. 수천 명 규모 검색, 다중 역사 운영, FPGA Re-ID 이식, 실명·교통카드 연계는 이 과제의 제출 범위가 아니다.

상세: [`docs/a3-2-embedding-track-extension.md`](docs/a3-2-embedding-track-extension.md), [`docs/subway-project-scope.md`](docs/subway-project-scope.md)

## 외부 데이터 검증 상태

외부 데이터 원본은 용량과 라이선스 문제로 저장소에 포함하지 않는다. `reports/dataset-manifest.json`에 출처와 재현 명령을 기록하고, 다운로드 후 `scripts/convert_mot.py`로 MOT annotation을 표준화한다. 현재 저장소 검증은 합성 데이터와 독립적인 150프레임 MP4 파이프라인까지 완료되었고, MOT17은 다운로드 후 동일한 평가기에 연결하는 어댑터와 변환기까지 준비되어 있다.
