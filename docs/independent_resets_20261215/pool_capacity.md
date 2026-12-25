# 물체 풀을 유지한 학습 환경의 처리 속도

2026-12-15 · Symmetric · `261215` 작업 트리 · Isaac Lab 2.3.2 · Isaac Sim 5.1 · RTX 3090

후속 시험에서 [40개 풀의 배치 가능 여부](pool15/README.md)와 [오프셋 및 충돌 형상이 손 접촉에 주는 영향](contacts/README.md)을 확인했다. 아래는 해당 시험 전의 기준 측정이다.

## 물리 구조의 변경 범위

환경별로 사용 물체를 선택하는 마스크와 물리 객체의 생성·삭제는 서로 다른 연산이다. `replicate_physics=False`는 시뮬레이션을 시작할 때 서로 다른 자산 구성을 읽을 수 있게 한다. 이미 생성한 View의 행이 이후 생성·삭제에 따라 자동으로 갱신되는 기능은 없다. [Isaac Lab의 복제 설명](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/how-to/multi_asset_spawning.html)과 [강체 생성 순서](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/tutorials/01_assets/run_rigid_object.html)

물리 객체를 제거하면 해당 객체가 연결된 [SimulationView가 무효화될 수 있다](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/extensions/runtime/source/omni.physics.tensors/docs/api/python.html#omni.physics.tensors.impl.api.SimulationView.is_valid). 이 프로젝트의 [기존 교체 시험](slot_geometry.csv)에서 강체의 자식 형상을 교체하자 복제 설정 두 조건 모두 첫 flush에서 View가 무효화됐다. [NVIDIA 포럼 사례](https://forums.developer.nvidia.com/t/adding-new-object-fails-after-previous-object-removal-due-to-invalid-physics-view/335726)에서는 시뮬레이션을 멈춘 뒤 삭제하고 재시작하도록 안내했다. 다른 환경의 에피소드를 계속 유지해야 하는 부분 리셋에서는 이 방식이 적합하지 않다.

[Isaac Lab 토론 #1736](https://github.com/isaac-sim/IsaacLab/discussions/1736)에서는 환경별로 물체를 미리 생성하고 사용하지 않는 물체를 옮겼으나 큰 풀의 충돌 처리 비용과 런타임 비활성화 실패를 보고했다. [토론 #2834](https://github.com/isaac-sim/IsaacLab/discussions/2834)에서도 충돌 속성을 리셋 때 바꾼 사용자가 Direct GPU API 오류를 보고했다. 대기 위치와 소프트웨어 버전은 각각 다르다.

## 배치 규칙과 물체 풀 분리

기존 풀은 10종을 5개씩 보유하며 최대 15개를 선반에 올린다. 제안 1은 종류별 사본을 4개로 줄이고 최소 선택 종류를 5종으로 늘린다. 아래 결과는 각 단계에서 같은 1,024개 seed를 기존 규칙과 새 규칙에 각각 적용한 CPU 배치 생성 시험이다. 물체 종류, 사본 순번, 위치, 회전까지 같은 행을 셌다. [단계별 측정값](pool_rule_comparison.csv)

| 조건 | 초기 | 배경 증가 진행률 50% | 최종 밀도 |
|---|---:|---:|---:|
| 40개 풀, 최소 선택 5종 | 306 | 139 | 139 |
| 40개 풀, 최소 선택 4종 | 1,022 | 1,022 | 139 |

[배치 생성기](../../src/contact_manipulation_symmetric/contact_manipulation_symmetric/placement/sampling.py#L876)는 요청 개수와 실제 보유량으로 필요한 최소 종류를 계산한다. Target 종류는 반복하지 않으므로 사본이 4개이면 13개까지는 총 4종이 가능하고 14–15개에는 최소 5종이 필요하다. 따라서 물리 풀의 사본 수와 배치 생성기의 최소 선택 종류를 독립 설정으로 두면 초기 배치 변화를 줄일 수 있다. 이 시험 후 [기본 설정](../../src/contact_manipulation_symmetric/contact_manipulation_symmetric/config/object_pool.py)을 최대 15개에서 종류별 사본 4개와 최소 선택 4종으로 변경했다.

이전 [수량 충족률](pool_cost.md#환경별-사용-마스크와-보유-수량)은 이미 만든 배치에 재고가 충분한지를 검사했다. 여기서는 최소 종류가 달라져 같은 난수로도 다른 구성이 뽑힐 수 있다. 기존 배치와 달라졌다는 사실만으로 배치 실패로 판정하지 않는다.

## GPU 시험 설계

1,024개 환경, seed 42, 15,000 iteration 배치 조건, 공용 평면, 물리 200 Hz, 제어 50 Hz, 영벡터 행동을 사용했다. 정책 추론 및 PPO 업데이트는 제외했다. 각 조건은 별도 프로세스 1회다. 준비 32스텝 후 리셋 없는 48제어 스텝과 매번 10환경씩 시간제한을 유도한 48제어 스텝을 측정했다. 각 조건은 8스텝씩 6블록이다. 물리 시간은 그 뒤에 12스텝씩 6블록을 구간별 GPU 동기화로 따로 측정했다. 메모리는 제어 시험 직후 전체 GPU 사용량이다. 프로세스별 최대치와 구분한다.

1. `current`는 50개 풀과 기존 배치 규칙이다.
2. `matched`는 강체 50개를 모두 유지하고 배치 생성기에 각 종류의 첫 네 사본만 전달했다. 반환된 ID를 50개 풀에 대응시키는 진단용 변환 시간도 리셋에 포함된다.
3. `proposed`는 40개 풀과 최소 선택 5종을 사용한다. `matched`와 초기 1,024개 전 환경에서 실제 물체의 종류·사본·위치·회전, Target과 Blocker의 종류, 접근 영역이 일치했다.
4. `offset5`는 `current`에서 YCB 4종의 접촉 오프셋만 5 mm로 바꿨다. 원래 값 20 mm와 변경 후 값은 PhysX의 유효 형상에서 읽었다. 다른 6종과 모든 물체의 rest offset은 그대로 유지했다.
5. `combined`는 `proposed`에서 YCB 접촉 오프셋만 5 mm로 바꿨다.

## 속도와 물리 검증 결과

| 조건 | 물리 1회 (ms) | 제어 1회 (ms) | 10환경 리셋 포함 제어 1회 (ms) | GPU 사용량 (MiB) |
|---|---:|---:|---:|---:|
| 현재 50개 | 50.07 | 229.74 | 327.19 | 9,256 |
| 50개, 제안 1과 같은 배치 | 46.15 | 230.17 | 316.34 | 9,368 |
| 제안 1, 40개 | 41.68 | 214.75 | 299.87 | 8,811 |
| 현재 50개, YCB 5 mm | 32.36 | 177.74 | 267.67 | 6,860 |
| 제안 1, 40개, YCB 5 mm | 30.12 | 170.48 | 254.80 | 6,669 |

풀 감소 효과는 같은 초기 배치의 두 번째와 세 번째 행에서 비교한다. 물리 9.69%, 리셋 없는 제어 6.70%, 리셋 포함 제어 5.21%가 단축됐다. 각 조건의 리셋 포함 블록 표준편차가 16.97 ms와 13.00 ms로 평균 차이 16.47 ms에 비해 커서 장기 개선 폭에는 불확실성이 있다. 50개를 유지하고 YCB 오프셋만 줄이면 리셋 포함 제어는 18.19% 단축됐다. 이 조건에서 GPU 사용량이 약 2.34 GiB 줄었으나 할당 원인별 기여도는 확인하지 않았다. 측정 중 각 조건에서 예상한 480회 리셋만 발생했다.

두 충돌체의 [contact offset 합](https://nvidia-omniverse.github.io/PhysX/physx/5.4.1/docs/AdvancedCollisionDetection.html)이 접촉점 생성 범위를 결정한다. YCB끼리는 40 mm에서 10 mm로 줄어든다. 오프셋이 클수록 접촉점이 늘 수 있고 작을수록 빠른 접촉에서 대응이 늦어질 수 있다. [Omni Physics 107.3 조정 지침](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/rigid_bodies_articulations/collision.html#configure-rest-and-contact-offsets)

초기 배치부터 리셋 없이 2.56초 동안 관측한 544환경에서 환경별 최대 물체 원점 XY 순변위의 95백분위는 50개 풀에서 20 mm와 5 mm 조건 각각 0.407 mm, 0.410 mm였다. 40개 풀에서는 0.418 mm, 0.398 mm였다. 나머지 480환경은 부분 리셋을 포함한다. 조건 사이의 마지막 자세 차이는 각 물체가 이동한 거리와 구분한다.

40개 풀의 환경 63에서 두 오프셋 조건의 주변 크래커 상자 마지막 위치가 19.25 mm 달랐다. 리셋 후 seed 2571957958193431841로 CPU 배치를 복원하고 실제 물체 ID와 순서를 확인했다. 물체 원점까지의 오프셋을 반영한 초기 위치 대비 XY 순변위 추정값은 20 mm 조건 19.25 mm, 5 mm 조건 0.04 mm였다. 같은 배치의 머스터드 병도 각각 9.14 mm와 0.50 mm 움직였다. 실제 접촉 상대와 원인은 이 기록으로 판정할 수 없다. 두 조건 모두 파지·밀기 중의 침투 깊이, 촉각 접촉, 과속, 낙하 검증이 남아 있다.

다음 후보는 충돌 형상이다. PhysX에서 종류별 첫 번째 강체를 조사한 결과 10종의 형상 수가 순서대로 2, 1, 2, 2, 1, 2, 2, 2, 1, 32였다. 머스터드 병이 47개 중 32개를 차지한다. [NVIDIA 포럼의 형상 비용 설명](https://forums.developer.nvidia.com/t/which-types-of-collision-are-gpu-compatible-and-which-ones-are-both/272994)과 [성능 가이드](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/guides/physics-performance.html)를 참고하면 볼록 형상 수를 줄여볼 수 있다. 수량만으로 물리 시간 기여도를 추정할 수 없으며 과거 단일 형상 시험의 결과는 [기존 기록](../CONTEXT.md#L5846)에 있다.

## 재현

[측정 코드](../../src/contact_manipulation_symmetric/tests/probe_pool_cost.py) · [요약](capacity_speed.csv) · [블록별 기록](capacity_blocks.csv) · [제어 시험 종료 시 환경별 최대 자세 차이](capacity_pose_checks.csv)

저장소 루트에서 Isaac Lab Python 환경을 사용한다. 출력 파일이 없는 새 경로를 지정한다. 현재 코드는 이 시험 후 적용한 Mustard 높이 보정을 포함한다. 실험을 시작하기 전 [object_pool.py](../../src/contact_manipulation_symmetric/contact_manipulation_symmetric/config/object_pool.py#L9)에서 `YCB_CONTACT_OFFSET_M = None`으로 설정하여 USD 기준 오프셋을 사용한다.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
probe=src/contact_manipulation_symmetric/tests/probe_pool_cost.py
out=outputs/pool_capacity_repeat
common=(--headless --device cuda:0 --iteration 15000 --native-only --repeats 3 --steps 8 --profiles 3)
python "$probe" "${common[@]}" --pool-size 40 --min-types 5 --output "$out/proposed.jsonl"
python "$probe" "${common[@]}" --pool-size 50 --min-types 4 --output "$out/current.jsonl"
python "$probe" "${common[@]}" --pool-size 50 --min-types 5 --match-four --output "$out/matched.jsonl"
python "$probe" "${common[@]}" --pool-size 50 --min-types 4 --ycb-contact-mm 5 --output "$out/offset5.jsonl"
python "$probe" "${common[@]}" --pool-size 40 --min-types 5 --ycb-contact-mm 5 --output "$out/combined.jsonl"
```
