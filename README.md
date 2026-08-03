# replace_V3D

모션 캡처와 포스 플레이트 신호에서 신체중심(COM), 외삽 신체중심(xCOM), 지지면(BoS), 안정성 여유(MoS), 3차원 관절각, 지면반력(GRF), 압력중심(COP), 관절 모멘트를 계산하는 Python 생체역학 파이프라인이다.

이 저장소는 공개용 코드 배포본이다. 원본 실험 데이터, 실제 참가자별 파생 결과, 개인정보, 내부 연구 기록은 포함하지 않는다.

## 1. 공개 데이터 정책

- 원본 C3D와 참가자 메타데이터 Excel은 공개하지 않는다.
- 실제 참가자별 CSV, 그림, HTML, 보고서도 공개하지 않는다.
- 예제의 `S001`, `S002`, `SYN`은 실제 참가자와 대응하지 않는 합성 식별자다.
- 실제 참가자와 합성 식별자를 연결하는 매핑 파일은 존재하지 않는다.
- `examples/generate_synthetic_trial.py`가 만드는 값은 코드 동작 확인용이며 연구 결과로 해석하면 안 된다.

## 2. 주요 기능

| 영역 | 기능 |
|------|------|
| C3D | 마커 궤적, 아날로그 신호, 포스 플레이트 메타데이터 읽기 |
| COM/xCOM | 분절 질량비 기반 전신 COM과 Hof 방식 xCOM 계산 |
| BoS/MoS | 발 마커 기반 지지면과 안정성 여유 계산 |
| 관절 운동학 | 3차원 관절각, 각속도, 각가속도, angular jerk 계산 |
| 운동역학 | GRF, COP, 관절 및 분절 모멘트 계산 |
| 시각화 | 시계열 격자 그림과 BoS·COM XY 애니메이션 생성 |

## 3. 저장소 구조

```text
replace_V3D-public/
├── main.py
├── config.yaml
├── examples/
│   └── generate_synthetic_trial.py
├── scripts/
├── src/replace_v3d/
└── tests/
```

`src/replace_v3d/`는 재사용 가능한 계산 로직을 담고, `scripts/`는 파이프라인 실행과 검증을 담당한다. `main.py`는 일괄 처리 순서를 조정한다.

## 4. 설치

Python 3.11 이상을 권장한다.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

Excel 자동화 스크립트는 Microsoft Excel과 xlwings가 동작하는 환경이 별도로 필요하다.

## 5. 입력 계약

전체 파이프라인을 실행하려면 사용자가 적법하게 보유한 다음 입력이 필요하다.

| 입력 | 기본 위치 | 설명 |
|------|-----------|------|
| 동적 C3D | `data/all_data/` | 섭동 시행의 마커와 포스 플레이트 신호 |
| 정적 C3D | `data/static_data/` | 참가자별 정적 자세 기준 |
| 이벤트 Excel | `data/perturb_inform.xlsm` | onset, trial 분류, 필요한 신체계측값 |
| 플랫폼 이동 CSV | `data/find_marker_velocity/` | 플랫폼 변위 템플릿 생성 입력 |

이 경로들은 `.gitignore`로 차단된다. 실제 입력 파일을 공개 저장소에 커밋하면 안 된다.

## 6. 실행

먼저 실험실의 무부하 포스 플레이트 자료로 관성 템플릿을 만든다.

```bash
python scripts/20_torque_build_fp_inertial_templates.py \
  --unload_data_dir /path/to/unload-data \
  --timing_csv /path/to/timing.csv
```

그다음 일괄 파이프라인을 실행한다.

```bash
python main.py \
  --c3d_dir data/all_data \
  --event_xlsm data/perturb_inform.xlsm \
  --out_csv output/all_trials_timeseries.csv \
  --overwrite
```

출력은 `output/` 아래에 생성되며 Git 추적 대상이 아니다.

## 7. 합성 예제와 테스트

합성 시계열 CSV를 만들려면 다음 명령을 실행한다.

```bash
python examples/generate_synthetic_trial.py
```

데이터 독립 단위 테스트와 공개 저장소 검사를 실행한다.

```bash
pytest tests
python scripts/check_public_release.py
```

## 8. 설정

`config.yaml`은 신호 필터, xCOM, 포스 플레이트 좌표, 플랫폼 이동 보정, 시각화 범주를 관리한다. 공개본의 경로는 저장소 상대경로다. 실제 연구 환경에서는 데이터 위치만 로컬 설정으로 바꾸고 개인정보가 포함된 경로를 커밋하지 않는다.

`config_aggregation_static_optional.yaml`은 정적 C3D가 없는 시행을 집계 단계에서 유지하는 대체 설정이다. 두 설정의 수치·좌표 규약은 실제 장비 구성에 맞는지 사용자가 검증해야 한다.

## 9. 제한사항

- 공개본에는 원본 데이터와 기준 출력이 없으므로 전체 파이프라인의 수치 재현성을 보장하지 않는다.
- 포스 플레이트 좌표와 관성 보정 템플릿은 실험실 장비에 종속된다.
- 이 코드는 연구용이다. 임상 판단이나 안전 관련 의사결정에 직접 사용하면 안 된다.

## 10. 저작권과 사용 허가

이 저장소에는 라이선스가 없다. 공개 열람은 복제, 수정, 재배포 또는 상업적 사용 권한을 부여하지 않는다.
