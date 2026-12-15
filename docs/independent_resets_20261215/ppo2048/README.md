# Symmetric의 2,048환경 학습 시간과 Mustard 초기 유격

2026-12-15 · `261215` 작업 트리 · RTX 3090 24 GB · Ryzen 7 3700X · Isaac Lab 2.3.2 · Isaac Sim 5.1

## 측정 조건

- [학습 코드](../../../src/contact_manipulation_symmetric/scripts/train.py)에서 seed 42로 새로운 정책을 학습했다. 별도 디렉터리에서 같은 명령을 두 번 실행했다. 실험별 `agent.yaml`은 동일하고 `env.yaml`에서는 로그 경로만 달랐다.
- 각 환경에 10종 × 4개의 물리 객체를 준비했다. YCB 네 종류에만 5 mm의 접촉 오프셋을 사용하고 Mustard는 원래 32개 볼록체를 유지했다. 2,048개 환경에 준비한 강체 수는 물체만 81,920개다.
- 물리 스텝은 5 ms, decimation은 4, 제어 간격은 20 ms였다. Headless에서 카메라 렌더링을 끄고 원래의 기하 기반 초기 관측을 사용했다. 환경이 종료될 때마다 각자 새 배치를 즉석에서 생성했다. 배치 작업자 수는 4다.
- 한 iteration에서 2,048환경 × 제어 36스텝으로 총 73,728개 전이를 수집했다. PPO는 8 epoch, epoch당 4개 미니배치, 미니배치당 18,432개 전이를 사용했다. Actor와 Critic은 각각 128차원 attention 출력과 빈 공간 슬롯 6개를 사용했다. 두 모델 모두 컴파일을 켰다.
- 실험당 2 iteration으로 제한했다. 기본 시간 페널티는 90,000회 학습 중 45,000회 이후부터 켜진다. 짧은 실행에서도 두 회차의 보상이 초반 설정을 따르도록 실험 명령에서만 `env.time_penalty_start_fraction=1.0`을 지정했다.
- RSL-RL이 출력한 수집 시간과 학습 시간을 더했다. 수집 시간에는 정책 추론, 물리 연산, 리셋 처리가 포함된다. 학습 시간에는 return 계산과 PPO 업데이트가 포함된다. 앱 시작, 최초 환경 생성, 로그 출력, 체크포인트 저장 시간은 제외했다. 구간 내 컴파일 비용은 포함된다.

## 실측 결과

**재실행의 두 번째 iteration은 143.34초였다.** 첫 번째 iteration은 두 실행에서 각각 251.52초와 209.82초였다. 후속 회차를 완료한 표본이 하나이므로 143.34초는 학습 초반의 단일 측정값이다.

| 실행 | 로그 iteration | 수집 (초) | PPO 업데이트 (초) | 합계 (초) | 전이/초 | 평균 에피소드 길이 (스텝) |
|---|---:|---:|---:|---:|---:|---:|
| 최초 | 0 | 187.707 | 63.817 | 251.524 | 293 | 1.08 |
| 재실행 | 0 | 162.066 | 47.751 | 209.817 | 351 | 1.08 |
| 재실행 | 1 | 140.350 | 2.991 | 143.341 | 514 | 1.06 |

재실행 두 회차의 시간 차이 66.476초 중 44.760초는 PPO 업데이트에서, 21.716초는 수집에서 줄었다. 모델 컴파일 등 최초 실행 비용의 영향은 개별적으로 분리하지 않았다. 두 번째 회차에서 수집이 전체 시간의 97.9%였다. 초기 정책의 평균 에피소드가 약 1스텝에 그쳐 새 배치와 초기 관측을 매번 대량으로 생성했다. 수집 시간에는 리셋 외에 정책 추론과 물리 계산도 들어간다. 종료 빈도가 달라지는 장기 학습 시간은 이 값으로 예측하기 어렵다.

재실행은 147,456개 전이와 체크포인트 2개를 남기고 정상 종료했다. 학습 루프는 353.62초, 프로그램 시작부터 종료까지 415.22초였다. 약 1초 간격으로 확인한 학습 프로세스의 GPU 메모리 최대 표본은 최초 13,284 MiB, 재실행 13,268 MiB였다. 측정 사이의 순간 최댓값은 알 수 없다.

[완료한 회차별 시간](iterations.csv) · [첫 실행 메모리](memory_first.csv) · [재실행 메모리](memory_repeat.csv)

첫 실행의 두 번째 rollout 중 CUDA 메모리 접근 오류가 발생했다. 로그에 남은 동기화 지점은 [초기 빈 공간 입력을 CPU로 복사하는 코드](../../../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/sensors.py#L1185)다. 같은 시각인 22시 56분 38초에 커널 로그가 해당 학습 PID에 대해 NVIDIA Xid 31과 주소 0의 가상 메모리 읽기 오류를 기록했다. 비동기 실행 특성상 이 위치만으로 최초 실패한 연산을 확정하기 어렵다. 실패한 회차의 경과 시간은 집계에서 제외했다. 오류 후 종료가 멈춘 해당 시험 프로세스를 정리하고 GPU 반환을 확인했다.

CPU 회귀 검사 46건이 통과했다. 로그 경로는 `outputs/ppo_2048_20261215/train.log`와 `outputs/ppo_2048_20261215/repeat/train.log`다.

## Mustard 선반 유격

[높이 계산](../../../src/contact_manipulation_symmetric/contact_manipulation_symmetric/placement/sampling.py#L72)에서 Mustard의 충돌 형상 최저점이 [원본 메시 하단보다 1.7080402 mm 낮은 점](../mustard/pieces.csv)을 반영했다. 기본 배치에서 메시 하단을 2.7080402 mm 높이에 두어 충돌 형상 기준 유격 1 mm를 확보한다. 다른 물체의 높이 계산과 XY 배치는 유지했다. 기존 `rollback` 배치에서는 지정된 유격 0.1 mm를 그대로 사용한다. 이 보정량은 현재 병의 USD와 충돌 형상을 기준으로 했다.

유격 검증은 PPO 측정과 분리했다. 15,000 iteration의 배치 규칙, 시드 42, 128환경으로 [보정 전 시험](../contacts/support.csv)과 동일한 환경 ID 및 슬롯의 병 199개를 확인했다. 선반 위에 새로 놓은 직후부터 200 ms 동안 수직 방향 접촉점의 최소 간격을 읽었다. 양수는 간격, 음수는 침투를 뜻한다.

| 지표 | 보정 전 | 보정 후 |
|---|---:|---:|
| 첫 스텝에서 침투한 병 | 199/199 | 0/199 |
| 첫 스텝 최소 간격 중앙값 | −0.7080 mm | +1.0001 mm |
| 200 ms 시점 최소 간격 중앙값 | −0.00077 mm | −0.00078 mm |
| 200 ms 시점 초기 대비 높이 변화 중앙값 | +0.708 mm | −1.000 mm |

보정 후 첫 스텝 간격은 0.9997–1.0004 mm였고 선반의 수직 반력은 모두 0 N이었다. 물체가 중력으로 내려와 안착하면서 관찰한 200 ms 중 가장 깊은 국소 침투는 0.0023 mm 미만, 가장 큰 수평 순변위는 0.023 mm 미만이었다. 이 시험에서는 초기 겹침이 해소됐다. 장기 학습 중 드물게 발생하던 선반 관통의 재발 여부는 판단할 수 없다.

[40스텝 요약](support_summary.csv) · [개별 병 측정값](support_samples.csv) · [측정 코드](../../../src/contact_manipulation_symmetric/tests/probe_pool_cost.py)

## 재현

Isaac Lab Python 환경을 활성화하고 저장소 루트에서 실행한다. 측정 스크립트는 기존 파일을 덮어쓰지 않으므로 새 출력 경로를 사용한다. 학습 실행 두 번과 선반 시험은 GPU를 공유하지 않도록 순차 진행했다.

```bash
report=docs/independent_resets_20261215/ppo2048
python "$report/measure.py"
python "$report/measure.py" --repeat
unset CONTACT_MANIPULATION_POOL_COPIES CONTACT_MANIPULATION_YCB_CONTACT_MM CONTACT_MANIPULATION_NUM_OBJECTS
python src/contact_manipulation_symmetric/tests/probe_pool_cost.py \
  --headless --device cuda:0 --iteration 15000 --num_envs 128 --seed 42 \
  --inspect-support --mustard-hulls 32 --output outputs/ppo_2048_20261215/support.jsonl
python "$report/summarize.py"
```

[실행 및 GPU 메모리 측정](measure.py) · [로그 집계 및 교차 검증](summarize.py)
