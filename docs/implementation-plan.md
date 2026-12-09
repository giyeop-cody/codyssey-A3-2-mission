# A3-2 구현 계획

이 문서는 `codyssey-A3-2-studylog`의 계획과 연결된 제출물 구현 순서다.

## 폴더 계약

```text
src/       실행 코드
 tests/     단위·게이트 테스트
data/      생성 스크립트만 추적, 영상·이미지는 gitignore
reports/   JSON 지표와 Markdown 표
figures/   재현 가능한 시각화
report/    최종 분석 보고서
```

## 요구사항 추적

| 요구 | 구현 | 검증 |
|---|---|---|
| 영상 입력·키 제어·FPS | `src/app.py` | 수동 체크리스트 + batch 실행 |
| MOG2·직접 EMA | `src/bgsubtract.py` | 조건별 마스크·오류율 |
| 모폴로지·윤곽선·bbox | `src/detector.py` | 정답 박스 대비 검출률 |
| ID 관리 | `src/tracker.py` | 생성/갱신/dropout/삭제 테스트 |
| 거리·Hungarian·IoU·Kalman | `src/matcher.py` | 동일 영상 ID Switch 표 |
| ORB/SIFT 재인식 | `src/reid.py` | 굿매칭/inlier 10종 표 |
| 성능·실패 분석 | `src/evaluate.py` | `reports/metrics.json` |

## 구현 원칙

1. 중심점 기준으로 매칭하고 ID는 재사용하지 않는다.
2. 검출, 매칭, ID 생명주기를 별도 모듈로 둔다.
3. UI 없는 환경에서도 batch 모드로 결과를 만들 수 있어야 한다.
4. 실측하지 않은 숫자는 보고서에 쓰지 않는다.
5. 미션 요구 미달은 갭 표에 명시한다.

## 개발 순서

P0 → P1 → P2 → P3 → P4 → P5 → P6 → P7 → P8. 각 단계마다 테스트와 재현 명령을 먼저 추가한다.
