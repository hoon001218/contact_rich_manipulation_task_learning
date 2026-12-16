# 대기 물체의 물리 활성화와 중력 상쇄 비용

2026-12-16 · Symmetric · RTX 3090 · 독립 배치 2,048환경 · 물체 40개씩 · 물리 100 Hz · 제어 50 Hz

**현재 학습의 중력 상쇄를 유지한다.** 외력을 보내는 시간은 줄었지만 리셋을 포함한 전체 제어 시간은 개선되지 않았다. PhysX 자체를 비활성화하는 방식은 과거 재활성화 오류가 있어 이번 측정에서 제외했다.

## 전환의 의미와 위험

[현재 구현](../../src/contact_manipulation_symmetric/contact_manipulation_symmetric/config/ur5e/scene.py#L1575)은 리셋 대상 환경의 사용 여부를 바꾼다. 모든 강체가 물리 계산에 남는다. 선반에 쓰는 물체는 중력을 그대로 받고, 공중에 대기하는 물체는 질량중심에 중력과 반대인 힘을 받는다. [Isaac Lab의 전송 코드](../../IsaacLab/source/isaaclab/isaaclab/assets/rigid_object_collection/rigid_object_collection.py#L178)는 매 물리 스텝에 0인 외력까지 전체 풀에 보낸다.

- [PhysX 시뮬레이션 OFF/ON](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/extensions/runtime/source/omni.physics.tensors/docs/api/python.html#omni.physics.tensors.impl.api.RigidBodyView.set_disable_simulations)은 재활성화한 강체가 수면 상태에 남을 수 있다. [기존 GPU 시험](../TRAINING_LOG.md#L4760)에서는 활성 물체의 좌표가 최대 8.9901 m 달라지고 다음 장면에서 CUDA 700이 발생했다. 이번에는 이 경로를 재실행하지 않았다.
- 기존 Kinematic 전환은 모든 환경의 사용 마스크가 같아야 한다. [현재 독립 리셋](../../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/events.py#L8464)은 이 조합을 허용하지 않는다. [과거 선반 낙하 검사](../shelf_drop_seed42/README.md)에서 새로 시작된 50건은 모두 직전까지 대기 중이던 물체에서 나왔다. 물리 모드 변경과 물체 위치 갱신의 영향은 분리하지 못했다.
- [중력 플래그만 전환한 과거 GPU 시험](../CONTEXT.md#2026-10-09-물체-종류중복밀집도역할-선지정-확장--검증-완료)에서도 플래그가 꺼진 대기 물체가 중력 가속도로 떨어졌다.

## 측정 방법

[비교용 스크립트](../../src/contact_manipulation_symmetric/tests/probe_pool_cost.py)의 `--parked-only` 옵션은 훈련 코드를 바꾸지 않는다. `native`는 기존 방식이다. `parked`는 동일한 힘과 토크를 PhysX 순서로 저장해 리셋한 행만 갱신하며 대기 물체의 인덱스에만 전송한다. 이때 대기 인덱스 목록은 리셋마다 다시 만든다. 두 방식 모두 모든 강체가 Dynamic 상태이며 중력 플래그, 충돌 형상, 마찰, 제어 설정은 유지했다. 버퍼 재사용 효과와 전송 대상 축소 효과는 따로 분리하지 않았다.

중단한 로컬 학습의 시드 117과 5,790회 배치 수준을 사용했다. 정책과 PPO는 실행하지 않고 행동은 영벡터로 고정했다. 두 프로세스에서 순서를 반대로 시작하고 각각 블록마다 순서를 교대했다. 제어 시간은 8스텝씩 측정했다. 별도 프로파일은 12물리 스텝씩 구간별로 GPU를 동기화했으므로 제어 시간에 더하지 않는다. 부분 리셋 13개는 최근 로컬의 평균 에피소드 길이 163스텝으로부터 2,048 / 163을 반올림한 값이다.

## 측정 결과

[두 실행의 원시 측정값](parking_2048.csv)에서 제어는 조건별 8블록, 별도 프로파일은 조건별 6블록의 평균이다. 변화율은 기존 시간 대비 차이다.

| 구간 | 기존 (ms) | 대기 물체만 전송 (ms) | 변화율 |
|---|---:|---:|---:|
| 물리 1스텝의 풀 외력 전송 | 0.762 | 0.462 | −39.35% |
| 물리 1스텝의 시뮬레이션 호출 | 43.433 | 43.068 | −0.84% |
| 리셋 없는 제어 1스텝 | 119.563 | 119.186 | −0.32% |
| 매번 13환경을 리셋한 제어 1스텝 | 164.236 | 165.503 | +0.77% |

부분 리셋에서 각 실행의 첫 구간은 먼저 실행한 방식에 따라 191.225 ms와 191.359 ms였다. 각 실행에서 첫 번째 비교 쌍 전체를 제외하면 160.289 → 162.095 ms였다. 부분 리셋을 포함한 여덟 쌍 중 대기 물체만 전송한 쪽이 빨랐던 경우는 세 쌍이다. 이 차이로 일관된 감속이나 가속을 단정하기 어렵다. 외력 전송만 보면 36제어 스텝 × 2물리 스텝당 약 22 ms가 절약되지만 리셋 때 버퍼와 인덱스를 갱신하는 비용이 추가된다. 그 비용은 개별 계측하지 않았다.

각 실행에서 처음 사용한 물체는 81,920개 중 16,445개, 대기 물체는 65,475개였다. 시작 시 서로 다른 사용 마스크가 1,807개였다. 832개 환경을 한 번씩 리셋한 결과 해당 행의 사용 마스크가 모두 바뀌고 다른 행의 마스크는 유지됐다. 통계를 읽은 시점에서 활성 동적 강체 수는 두 방식 모두 83,968개였다. 이 값은 풀과 선반 수의 합과 같고 개별 강체별 비용은 알 수 없다.

각 블록의 검사에서 중심이 1 m 미만인 사용 물체는 0개였고 대기 위치의 최대 오차는 0.0134 mm였다. 각 실행 마지막에 대기 물체만 전송하면서 환경별 사용 물체 하나를 공중에서 놓았다. 100 ms 뒤 2,048개 모두 수직 속도가 −0.9810 m/s였고 수평 속도와 회전 속도는 0이었다. 뒤따르는 `pulse` 행은 별도 외력을 가한 진단이며 속도 집계에서 제외했다. 두 프로세스가 정상 종료됐고 대기 물체 관련 CPU 단위 검사 6건도 통과했다. 측정 사이의 일시적 관통, 실제 조작 중의 접촉, 장기 학습 안정성 및 PPO를 포함한 시간은 평가하지 않았다.

## 재현

저장소 루트에서 Isaac Lab 환경을 사용한다. 같은 출력 경로가 이미 있으면 새 파일명을 지정한다.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
probe=src/contact_manipulation_symmetric/tests/probe_pool_cost.py
args=(--headless --device cuda:0 --num_envs 2048 --seed 117 --iteration 5790 --forced 13 --steps 8 --repeats 4 --profiles 3 --parked-only)
python "$probe" "${args[@]}" --output outputs/park16_normal.jsonl
python "$probe" "${args[@]}" --reverse --output outputs/park16_reverse.jsonl
```
