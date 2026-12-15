# YCB 접촉 오프셋과 Mustard 충돌 형상 검증

2026-12-15 · Symmetric · Isaac Lab 2.3.2 · Isaac Sim 5.1 · RTX 3090

가장 큰 시간 단축은 YCB 네 종류의 접촉 오프셋을 5 mm로 바꿨을 때 나타났다. 물체 풀 축소는 장면 구성을 바꾸고, Mustard의 볼록체 수는 손으로 병을 누르는 동안의 접촉에도 영향을 줄 수 있다. 기존 실험과 비교할 때는 한 번에 한 설정만 변경한다.

## 사용 방법

아래 비교가 끝난 뒤 학습 기본값을 **환경당 40개, YCB 5 mm, Mustard 32개 볼록체**로 바꾸고 Mustard만 1.7080402 mm 높여 놓았다. 이 문서의 성능과 지지면 측정은 높이 보정 전 기록이다. 현재 기본값으로 실행할 때는 별도 환경 변수가 필요 없다.

기존 50개 풀과 USD 원본 오프셋을 비교하려면 아래 두 변수를 지정한다. 변수는 독립적으로 사용할 수 있고 스폰 높이 보정은 유지된다. 재개와 재생에도 같은 환경 변수를 사용한다.

```bash
CONTACT_MANIPULATION_POOL_COPIES=5 \
CONTACT_MANIPULATION_YCB_CONTACT_MM=usd \
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/scripts/train.py --num_envs 1024 --headless
```

[기본값 변경 전 40개 풀과 5 mm 조합 시험](optin.jsonl)에서 환경 128개에 강체 5,120개가 생성됐다. PhysX에서 YCB 2,048개 강체에 속한 18,944개 형상의 오프셋이 모두 5 mm였고 rest offset은 0이었다. 제어 시험 중 시간제한을 유도한 40회만 리셋됐다. 물체 형상 수는 실험용 측정 스크립트에서만 변경했다.

## 1. 풀을 유지하는 이유

[Isaac Lab 2.3.2 강체 튜토리얼](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/tutorials/01_assets/run_rigid_object.html#the-code-explained)은 시뮬레이터 초기화 후 새 물리 prim을 추가하면 예측하기 어려운 동작이 발생할 수 있다고 경고한다. 이때의 초기화는 시뮬레이션을 재생하는 `sim.reset()`이다. 에피소드 경계마다 기존 객체의 위치와 속도를 바꾸는 동작은 튜토리얼에도 나온다. [이 프로젝트의 교체 시험](../slot_geometry.csv)에서 복제 설정을 바꾸어도 실행 중 형상 교체로 뷰가 무효화됐다.

[최종 밀도 1,024개 장면](../pool15/README.md)에서 15개를 채운 장면은 50개 풀에서 1,007개, 40개 풀에서 1,012개였다. 40개 풀에서 각 종류의 재고는 네 개다. Target 종류를 하나만 놓으므로 네 종류로는 최대 13개가 가능하다. 14개부터 최소 다섯 종류가 필요하다. 50개 풀의 15개 장면 중 75개는 다섯 번째 사본이 필요했다. 시드가 같더라도 추첨 범위가 바뀌므로 장면 전체가 같은 경우는 139/1,024개였다.

## 2. 접촉 오프셋의 의미

[원본 USD 속성](source_offsets.csv)은 프로젝트 충돌 형상 감사 기록의 `authored.colliders`에서 추출했다. 네 자산의 USD에 0.02 m가 명시되어 있고 rest offset은 0이다. 이 값은 미터 단위에서 [PhysX의 기본값](https://nvidia-omniverse.github.io/PhysX/physx/5.4.1/docs/AdvancedCollisionDetection.html#tuning-shape-collision-behavior)과 일치한다. 자산 제작자가 그 값을 선택한 별도 사유는 확인되지 않았다.

두 충돌 형상의 접촉 오프셋 합은 가까워지는 중 접촉점을 미리 생성할 수 있는 거리다. 두 YCB끼리는 40 → 10 mm로 줄어든다. 각 형상의 크기, 정지 시 목표 간격, 촉각 센서의 힘 임계값은 유지한다. 오프셋을 줄이면 근처에서 관리하는 접촉점이 줄 수 있다. 빠르게 접근할 때는 접촉 제약을 걸기까지 남은 여유도 줄어든다. [Omni Physics 조정 지침](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/rigid_bodies_articulations/collision.html#configure-rest-and-contact-offsets)

## 3. 연산 시간과 메모리

![풀 크기, YCB 오프셋, Mustard 볼록체 수에 따른 시간과 메모리](resources.png)

시드 42, 최종 밀도 1,024환경, 물리 200 Hz, 제어 50 Hz, 영벡터 명령을 사용했다. 각 설정을 별도 프로세스에서 한 번 실행했다. 제어 32스텝을 예열하고, 리셋 없이 48스텝, 매 제어 스텝 10환경을 리셋하며 48스텝을 측정했다. 그림의 오차 막대는 8스텝씩 6블록 평균의 표본표준편차다. 물리 시간은 별도 동기화 구간 12스텝씩 6블록으로 측정했다. GPU 사용량은 제어 시험 직후 장치 전체 사용량이다. 정책 추론과 PPO 업데이트는 제외했다.

| 풀 | YCB (mm) | Mustard 볼록체 | 물리 1회 (ms) | 제어 1회 (ms) | 리셋 포함 제어 1회 (ms) | GPU (MiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 20 | 32 | 50.07 | 229.74 | 327.19 ± 11.17 | 9,256 |
| 50 | 5 | 32 | 32.36 | 177.74 | 267.67 ± 13.57 | 6,860 |
| 40 | 5 | 32 | 29.99 | 169.52 | 252.59 ± 13.13 | 6,698 |
| 40 | 5 | 8 | 29.42 | 165.91 | 249.09 ± 14.59 | 6,115 |
| 40 | 5 | 4 | 29.02 | 168.79 | 247.35 ± 16.00 | 6,073 |
| 40 | 5 | 1 | 28.68 | 164.58 | 247.26 ± 12.75 | 5,986 |

첫 두 행은 [앞선 측정](../capacity_speed.csv)에서 배치를 고정한 결과다. YCB 오프셋만 줄이면 리셋 포함 시간이 18.19% 단축됐다. 둘째 행과 셋째 행 사이에는 배치 변화도 포함된다. [동일 배치의 풀 크기 대조](../pool_capacity.md)에서 50 → 40개의 단축 폭은 5.21%였다.

이번 시험의 마지막 네 행은 초기 물체 ID·역할·위치가 일치하고 자세 쿼터니언의 성분 차이는 최대 0.00000025 이내였다. 32 → 8개로 줄이면 환경당 전체 풀의 충돌 형상 수가 188 → 92개로 줄었다. GPU 사용량은 약 583 MiB 감소했다. 제어 스텝의 3.51 ms 단축은 블록 간 편차보다 작아 추가 속도 개선이 반복될지 확정하기 어렵다.

[형상별 집계](speed.csv) · [블록별 시간](blocks.csv) · [그림 재생성](plot.py)

## 4. 손으로 밀거나 감쌀 때

[접촉 시험](../../../src/contact_manipulation_symmetric/tests/probe_ycb_contacts.py)은 400 × 400 mm 고정 지지판에 YCB 한 개를 놓고 실제 UR5e와 손의 충돌 형상, OSC 및 손 관절 제어기를 사용했다. 손바닥을 기준으로 45, 60, 75 mm 위치에 각각 배치했다. 밀기는 손을 펴고 손목의 이동 목표를 60 mm로 늘리며 5.6초까지 관찰했다. 감싸기는 손을 반쯤 닫고 완전히 닫아 6–8초 동안 유지한 뒤 다시 펼 때까지 총 10.3초를 관찰했다. 접촉력과 침투는 200 Hz로, 접촉 패드 수와 팔 과속은 50 Hz로 확인했다. 물리 반응을 보기 위해 과속 이후에도 계속 제어했다.

오프셋 비교는 원래 충돌 형상으로 4종 × 3개 위치 × 2개 환경 ID에서 진행했다. 두 번째 실행에서 같은 물체의 20 mm와 5 mm를 서로 바꿔 동일한 환경 ID에서 각 조건을 모두 관찰했다. 조건마다 서로 다른 배치는 12가지다. 물체별 사본 슬롯은 달라지며 두 환경 ID를 독립된 장면 표본으로 해석할 수 없다.

| 동작 | 오프셋 | 손 접촉 | 최대 침투 중앙값 / 최댓값 (mm) | 유지 중 평균 패드 수 | 1 rad/s 초과 사례 | 지지판 이탈 후 낙하 |
|---|---:|---:|---:|---:|---:|---:|
| 감싸기 | 20 mm | 24/24 | 0.845 / 7.124 | 3.09 | 19/24 | 0/24 |
| 감싸기 | 5 mm | 24/24 | 0.844 / 7.406 | 3.12 | 18/24 | 0/24 |
| 밀기 | 20 mm | 24/24 | 0.018 / 0.110 | — | 7/24 | 1/24 |
| 밀기 | 5 mm | 24/24 | 0.021 / 0.110 | — | 8/24 | 2/24 |

최대 침투는 법선 힘 0.01 N 초과인 손–물체 접촉점의 음의 간격 중 가장 큰 크기다. 접촉은 손 링크별 합력의 크기를 더한 값이 0.01 N을 넘었는지로 판별했다. 감싸기에서 최대 침투는 두 설정 모두 75 mm 위치의 토마토 수프 캔에서 나왔다.

지지판 이탈은 강체 원점이 중심으로부터 가로 또는 세로 200 mm를 넘은 첫 시점, 낙하는 초기 높이보다 100 mm 넘게 내려간 첫 시점이다. 세 건 모두 Mustard 60 mm 밀기였다. ID 51에서는 양쪽 설정으로 이탈했고, ID 50에서는 5 mm에서만 이탈했다. 모두 4.17–4.20초에 지지판 밖으로 나간 뒤 4.565–4.625초에 낙하 기준을 충족했다. 지지판 위에서 수직으로 관통한 사례로 볼 근거가 없다. 표본이 작아 고속 충돌이나 실제 정책에서 두 설정이 동등하다고 말하기 어렵다.

[환경 ID별 48쌍](pairs.csv) · [첫 번째 실행](trials.csv) · [오프셋 교환](trials_swapped.csv)

오프셋 교환 시험 한 번은 PhysX CUDA 오류 719로 중단됐다. 해당 실행은 제외하고 같은 조건으로 다시 실행해 2,060스텝을 완료했다. 중단 원인은 규명되지 않았다.

## 5. Mustard를 8개 볼록체로 바꿀 수 있는가

![원본 및 PhysX에서 추출한 충돌 형상](../mustard/hulls.png)

32개와 8개 충돌 형상의 체적 IoU는 99.17%다. 몸통 두 조각의 꼭짓점은 같고, 어깨와 병목을 구성하는 조각이 30개에서 6개로 줄었다. 4개에서는 상부가 2개로 줄어 병목 옆의 공간까지 더 많이 채운다. 단일 볼록체에서는 바닥 지지면이 달라져 로봇이 정지한 시험에서도 836개 모두 2.1 mm 이상 이동했다. [단면, 부피, 바닥 기울기 비교](../mustard/README.md)

![손을 펼 때 병의 기울기 변화](release.png)

가로축은 시간이며 8–9.5초에 손을 편다. 위쪽 숫자는 손바닥을 따라 정한 초기 위치다. 실선과 점선은 각 위치에 사용한 두 환경 ID를 나타낸다. 같은 선 모양끼리 32개와 8개를 비교한다. 두 조건의 접촉 오프셋은 5 mm이고, 각 환경에서 두 형상의 시작 자세와 받침대 위치를 맞췄다. 물리 스텝 200 Hz의 최댓값은 [12쌍의 비교표](pieces.csv)에, 그래프에 사용한 제어 스텝 50 Hz의 기울기는 [시간별 기록](release.csv)에 남겼다. [형상 교환 실행](trials_pieces.csv)

- 45 mm에서는 두 모델 모두 손을 편 뒤 약 52–53°까지 기울었다.
- 60 mm에서는 한 환경에서 최대 기울기가 65.5°에서 25.6°로 작아졌고 다른 환경에서는 두 형상 모두 약 18.5°였다.
- 75 mm에서는 6–8초 동안 네 경우 모두 평균 5개 패드가 닿았다. 이후 두 환경에서 8개 모델은 최대 90.9°까지 기울었고, 32개 모델은 같은 10.3초 관찰 구간에서 최대 58.7–60.7°였다. 관찰 종료 후의 상태는 알 수 없다.

형상 교환으로 사본 슬롯도 달라진다. 세 위치에서 특정 접촉의 결과가 얼마나 민감한지는 확인했지만, 경향을 정책 전체에 일반화하거나 차이를 모두 병목 형상으로 설명할 수는 없다. 8개는 GPU 메모리가 부족할 때의 비교 후보로 남긴다. 학습 기본 형상은 32개를 유지한다.

### 스폰 높이에서 확인한 별도 문제

32·8·4개 모델의 최저점은 배치에 쓰는 원본 메시보다 1.708 mm 아래다. 원본 메시 기준 유격 1 mm를 적용하면 첫 접촉에서 0.708 mm 겹칠 것으로 예상된다. 실제 선반 128환경에서 32개 형상의 병 199개를 조사했다. 수직 법선의 절댓값이 0.95를 넘는 접촉점의 최소 간격이 첫 스텝에 모두 −0.708 mm 부근이었다. 두 번째 스텝의 중앙값은 −0.0011 mm였다. 로봇 조작과 무관하게 시작 직후 발생한 일시적인 겹침이다. 선반 관통이나 발사의 원인은 이 결과만으로 특정할 수 없다. 접촉 오프셋은 물체 하단 위치를 바꾸지 않으므로, 병의 충돌 형상 하단을 기준으로 스폰 높이를 검토할 필요가 있다. 이번에 스폰 높이는 변경하지 않았다. [5, 10, 200 ms의 측정값](support.csv)

## 재현

저장소 최상위에서 Isaac Lab 환경을 활성화하고 실행한다. 실험 전용 파일 덮어쓰기를 막기 위해 출력 대상은 비어 있어야 한다. 원본 오프셋은 `outputs/contact_manipulation/object_collision_audit_20261014/assets.json`과 로컬 USD를 대조했다. 아래 측정은 별도 프로세스에서 순차 실행한다. 현재 코드로 다시 측정하면 풀 속도와 선반 유격 시험에 Mustard의 높이 보정이 포함된다. 기존 1 mm 유격과 보정 후의 차이는 [후속 시험](../ppo2048/README.md)에 기록했다.

```bash
unset CONTACT_MANIPULATION_POOL_COPIES CONTACT_MANIPULATION_YCB_CONTACT_MM CONTACT_MANIPULATION_NUM_OBJECTS
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
tests=src/contact_manipulation_symmetric/tests
out=outputs/mustard_20261215
report=docs/independent_resets_20261215/contacts
mkdir -p "$out"
for n in 32 8 4 1; do
    python "$tests/probe_pool_cost.py" --headless --device cuda:0 --iteration 15000 \
        --num_envs 1024 --native-only --repeats 3 --steps 8 --profiles 3 \
        --pool-size 40 --min-types 4 --spawn-ycb-mm 5 --mustard-hulls "$n" \
        --output "$out/r1_$n.jsonl" > "$out/r1_$n.log" 2>&1 || break
done
python "$tests/probe_pool_cost.py" --headless --device cuda:0 --iteration 15000 \
    --num_envs 128 --pool-size 40 --min-types 4 --spawn-ycb-mm 5 --mustard-hulls 32 \
    --inspect-support --output "$out/support_32.jsonl"
python "$tests/probe_ycb_contacts.py" --headless --device cuda:0 --output "$out/aligned"
python "$tests/probe_ycb_contacts.py" --headless --device cuda:0 --swap-pairs --output "$out/swapped"
python "$tests/probe_ycb_contacts.py" --headless --device cuda:0 --swap-mustard --output "$out/pieces"
python "$report/analyze.py"
python "$report/plot.py"
```

[집계 코드](analyze.py)는 원시 결과가 필요하다. [그림 코드](plot.py)는 저장된 CSV만으로 실행할 수 있다. 원본 형상과 단면은 [형상 분석](../mustard/README.md#재현과-자료)에서 다시 그릴 수 있다.
