# extras — 탐색적 확장 (핵심 과제 범위 밖)

이 폴더의 문서는 A3-2 **핵심 산출물**(MOG2 배경차분 → 윤곽선 검출 → `Tracker` ID 생명주기 → ORB 재인식 →
정량 보고서) 과는 별개로, **이후 과정(A4~A6, M 과정)으로 이어질 탐색 아이디어**를 메모한 것이다.
채점 대상이 아니며, 핵심 파이프라인 코드(`src/*.py`)와는 독립적이다.

| 파일 | 내용 | 성격 |
|---|---|---|
| `subway-project-scope.md` | 지하철 객체 카운팅 확장 구상 | 아이디어 스케치 |
| `architecture-2022-inference.md` | 추론 서빙 아키텍처 구상 | 아이디어 스케치 |
| `a3-2-embedding-track-extension.md` | 외형 임베딩(ReID) 추적 확장 구상 | 아이디어 스케치 |
| `mission-vs-ai-two-tracks.md` | 본 미션(고전적 CV) vs AI 두 트랙 비교 | 학습 메모 |

> 실영상/MOT 검증 인프라(`scripts/convert_mot.py`, `reports/mot17-*`, `reports/dataset-manifest.json`,
> `docs/local-agent-validation-plan.md`)는 이 폴더가 아니라 본체에 두며, `README` 갭 표·`local-agent-validation-plan.md`
> 에서 "실영상 검증(미실행)" 으로 명시적으로 관리된다.
