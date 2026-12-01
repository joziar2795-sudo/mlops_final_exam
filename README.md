# 펭귄 신체 치수 기반 종 분류 서비스

## 1. 서비스 목적과 구성
- **사용 대상 및 목적**: 생태 데이터 입문자나 연구 보조자가 펭귄의 신체 측정값을 입력하면 3가지 종(`Adelie`, `Chinstrap`, `Gentoo`) 중 하나를 예측해 주는 간단한 분류 서비스입니다.
- **입력 정보**: `bill_length_mm`(부리 길이, mm), `bill_depth_mm`(부리 두께, mm), `flipper_length_mm`(날개 길이, mm), `body_mass_g`(체중, g)
- **출력 결과**: 예측된 펭귄 종(`predicted_species`)과 예측 확률(`confidence`)
- **구성 선택 이유**: 상시 웹 화면이나 24시간 서버가 필요한 서비스가 아니므로, 필요한 시점에 명령어로 실행하는 CLI 스크립트(`src/train_and_eval.py`, `src/predict.py`) 형태로 단순하게 구성했습니다.

## 2. 데이터와 모델
- **데이터 출처 및 사용 조건**: Palmer Penguins 공개 데이터셋 (`mwaskom/seaborn-data`, CC0 퍼블릭 도메인 라이선스로 공개·재배포 가능)
- **데이터 의미 및 전처리**: 데이터 1건은 펭귄 1마리의 측정 기록입니다. 원본 344건 중 입력값이나 정답에 결측치(`NaN`)가 있는 2건을 제외하여 총 342건(`data/penguins_clean.csv`)을 사용했습니다. 예측 시 알 수 없는 정보나 정답(`species`)이 입력에 들어가지 않도록 위 4개 수치 컬럼만 입력으로 분리했습니다.
- **데이터 분할**: 학습용 80%(273건) / 평가용 20%(69건)으로 층화 추출(`stratify=species`, `random_state=42`)했습니다.
- **모델**: `scikit-learn`의 `DecisionTreeClassifier(max_depth=2)` (`models/penguin_model_v1.pkl`)

## 3. 클라우드 실행 환경
- **사용 서비스 및 리전**: Google Colab (`US / Iowa / Council Bluffs`, Google LLC)
- **실행 환경**: Linux x86_64, Python 3.13.18, scikit-learn 1.6.1
- **데이터 및 결과 위치**:
  - 원본/정제 데이터: `data/penguins_raw.csv`, `data/penguins_clean.csv`
  - 모델 파일: `models/penguin_model_v1.pkl`
  - 평가 요약: `results/eval_summary.json`
  - 실행 로그: `results/execution_log.jsonl`
- **선택 이유**: 별도 클라우드 서버를 상시 띄우면 관리와 비용 부담이 생기므로, 무료 브라우저 환경에서 Python 머신러닝 코드를 바로 실행할 수 있는 Google Colab을 사용했습니다.

## 4. 결과 평가
- **평가 기준 및 비교**: 같은 평가 데이터 69건에 대해 단순 기준 모델(가장 많은 종으로 무조건 예측하는 `DummyClassifier`)과 내 모델을 정확도(Accuracy)로 비교했습니다.
  - 기준 모델(최빈값) 정확도: `0.4348`
  - 내 모델(`DecisionTreeClassifier`, `max_depth=2`) 정확도: `0.9855` (69건 중 68건 정답, 1건 오답)
- **정상 입력 동작 검사**: `bill_length_mm=39.1, bill_depth_mm=18.7, flipper_length_mm=181.0, body_mass_g=3750.0` 입력 시 `Adelie` (확률 `0.9664`)로 정상 출력됨을 확인했습니다.
- **오답 1건 분석**:
  - 입력: `bill_length_mm=43.2, bill_depth_mm=16.6, flipper_length_mm=187.0, body_mass_g=2900.0`
  - 실제 종: `Chinstrap` / 모델 예측: `Adelie`
  - 원인: 트리 깊이를 `max_depth=2`로 단순하게 제한했기 때문에, 부리 길이가 비교적 짧고 체중이 가벼운 `Chinstrap` 경계 개체를 `Adelie`로 분류했습니다.
- **측정하지 못한 부분 및 한계**: 전체 표본이 342건으로 작고, 서식지 섬(`island`)이나 성별(`sex`) 정보를 입력에서 제외했기 때문에 신체 치수가 겹치는 개체에서는 오차가 발생할 수 있습니다.

## 5. 실행 기록 및 오류 복구
- **실행 기록 관리**: `src/predict.py` 실행 시마다 실행 시각(KST), 성공/실패 여부, 모델 버전, 입력값, 결과 파일 위치를 `results/execution_log.jsonl`에 누적 기록합니다. 코드 변경 이력은 Git 커밋으로 관리합니다.
- **오류 재현 및 수정 사례**:
  1. **실패 명령**: `python3 src/predict.py --bill_depth 18.7 --flipper_length 181 --body_mass 3750` (필수 입력값 `--bill_length` 누락)
  2. **오류 메시지**: `[FAILED] ValueError: 필수 입력값 누락: ['bill_length_mm']`
  3. **영향**: 입력 검증 단계에서 실행이 중단되고 `results/execution_log.jsonl`에 `FAILED` 상태로 기록되었습니다.
  4. **수정 및 재실행**: 누락된 `--bill_length 39.1` 값을 추가해 다시 실행한 결과 `2026-12-01 16:44:02 KST`에 `SUCCESS` (`Adelie`, 확률 `0.9664`)로 정상 처리되었습니다.

## 6. 설치 및 실행 방법

    pip install -r requirements.txt
    python3 src/train_and_eval.py
    python3 src/predict.py --bill_length 39.1 --bill_depth 18.7 --flipper_length 181 --body_mass 3750

## 7. 권한, 비용 관리 및 자원 정리
- **접근 권한**: GitHub 저장소는 Public으로 누구나 조회 가능하며 쓰기 권한은 본인 계정에만 있습니다. 실행 환경인 Google Colab은 본인 Google 계정으로만 접근하며 별도 API 키나 인증 토큰을 코드에 포함하지 않았습니다.
- **비용 및 제한**: Google Colab 무료 티어를 사용해 유료 GPU/TPU 과금이 발생하지 않도록 제한했습니다. (일정 시간 미사용 시 런타임 자동 종료)
- **자원 정리**: 실습 종료 후 Colab 메뉴 `런타임 > 런타임 연결 해제 및 삭제`로 임시 가상환경과 `/content` 작업 파일을 정리했습니다. 결과 확인에 필요한 코드, 공개 데이터, 모델, 실행 로그만 GitHub 저장소에 보관합니다.

## 8. 참고 자료 및 본인 구현 부분
- **참고 자료**: `mwaskom/seaborn-data` Palmer Penguins 데이터셋, `scikit-learn` 공식 문서
- **본인 구현**: 데이터 정제 및 학습/평가 스크립트(`src/train_and_eval.py`), 입력 검증 및 실행 로그 저장 스크립트(`src/predict.py`), 오류 재현·복구 및 재실행 검증
## 9. 새 폴더 재실행 검증 및 자원 정리 결과
- **대상 커밋**: `02eed45`
- **재실행 환경**: Google Colab 새 폴더(`/content/repro_check/mlops_final_exam`), `Python 3.13.18`, `scikit-learn 1.6.1`, `pandas 2.2.3`, `joblib 1.6.0`
- **재실행 결과** (`2026-12-01 16:51:41 KST`):
  - `src/train_and_eval.py`: 기준 모델 `0.4348` / 내 모델 `0.9855` (오답 1건) 동일하게 재현됨
  - `src/predict.py`: `SUCCESS` (`Adelie`, 확률 `0.9664`) 정상 출력 확인
- **자원 정리 후 상태 조회**: `rm -rf`로 `/content/mlops_project`, `/content/mlops_project.zip`, `/content/repro_check` 삭제 후 `ls -la /content` 조회 시 기본 폴더(`.config`, `sample_data`)만 남은 것을 확인했고, Colab `런타임 연결 해제 및 삭제`로 VM 자원을 최종 정리했습니다.
