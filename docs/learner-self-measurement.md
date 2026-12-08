# 학습자 본인 측정·확인 체크리스트

평가 문항은 "**본인의 실험 결과**로 설명"을 요구한다. 지금 레포의 실제 영상 30사건 기록(`reports/manual-review/`)은
AI(Codex) 시각 검토이고, GUI 키 입력은 코드로 주입해 확인했다. 아래 항목은 **학습자가 직접** 해야 하며,
채우기 전에는 보고서·README 에 '본인 측정 완료'라고 쓰지 않는다.

상태: **미완료** (worksheet 30행 모두 `not_measured`)

## 1. 물리 키보드·웹캠 확인 (Q1-01, Q1-03)

```bash
python -m src.app --input 0 --snapshot-dir snapshots        # 웹캠
python -m src.app --input 내영상.mp4 --snapshot-dir snapshots  # 영상 파일
```

- [ ] 창이 뜨고 좌상단 FPS 가 바뀐다
- [ ] 움직이는 물체에 초록 박스·`ID n`·파란 궤적이 그려진다
- [ ] `p` 일시정지 → 다시 `p` 재개
- [ ] 일시정지 중 `s` → `snapshots/snapshot-날짜-시각-f프레임.jpg` 생성, 두 번 누르면 파일 2개(덮어쓰지 않음)
- [ ] `q` 종료, 아무 키도 안 눌러도 1분 이상 안정
- 확인 날짜·OS·카메라: ______

## 2. 실제 조건 영상 촬영 (원문 §4.6: 20~30초, 10/10/5/5)

| 조건 | 촬영 방법 | 횟수 |
|---|---|---:|
| single | 한 사람(또는 물건)만 화면을 가로지른다 | 10 |
| cross | 두 사람이 서로 엇갈려 지나간다 | 10 |
| pause | 걷다가 3초 이상 **멈췄다가 다시** 걷는다 | 5 |
| light | 걷는 동안 **실제 조명**을 켜거나 끈다(디지털 밝기 조절 아님) | 5 |

## 3. 기록 방법

1. 각 영상을 앱으로 재생하고 `p` 로 멈춰 가며 프레임 번호를 본다(스냅샷 파일명에 프레임 번호가 남는다).
2. `reports/learner-measurement-worksheet.csv` 한 행씩 채운다.
   - ID Switch: 같은 사람의 ID 가 바뀌고 새 ID 가 5프레임 이상 유지되면 1회
   - 추적 실패: 보이는데 10프레임 이상 박스/ID 가 없으면 1회
   - 50% 이상 가려진 프레임은 `occlusion_excluded_frames` 로 따로 적는다
   - `recorded_by` 에 본인 이름, `status` 는 `learner_measured`
3. 재인식(권장): 타겟 물건 사진을 찍어 `--reference 사진.png --reid-log reports/reid-log-real.csv` 로 실행하고, 다시 나타났을 때 ID 가 유지되는지 로그로 본다.
4. 다 채우면 `report/analysis.md` §8 에 본인 측정 표를 추가하고, 이 문서 상태를 **완료**로 바꾼다.
