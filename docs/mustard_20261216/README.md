# Mustard 병의 충돌 형상과 선반 지지

2026-12-16 · Symmetric · RTX 3090 · 100 Hz 물리 · 50 Hz 제어 · 물체 풀 40개

**학습에서는 32개 볼록체와 기존 스폰 높이를 유지한다.** 병의 바닥은 단순화 후에도 평평하다. 하지만 손을 펴거나 밀 때 원본에서 버티던 자세가 달라졌고, 리셋을 포함한 제어 시간 단축도 확인하지 못했다. 학습 코드와 원본 USD는 변경하지 않았다.

## 선반 위에 놓자마자 넘어지는가

[PhysX에서 추출한 형상](geometry.csv) 32·24·20·16·12·8·4개의 바닥 꼭짓점 6개와 지지 면적 2,983.06 mm²가 모두 같았다. 아래쪽 볼록체 2개와 전체 XY 외곽도 동일했다. [이전 검사](../independent_resets_20261215/mustard/README.md)에서 바닥이 한 점에 닿은 단일 볼록체는 후보에서 제외했다.

충돌 형상은 원본 메시보다 1.70804 mm 아래에 있다. [학습 배치 함수](../../src/contact_manipulation_symmetric/contact_manipulation_symmetric/placement/sampling.py#L72)가 이미 이 차이를 보정한다. 실제 선반에서 메시 하단은 선반 위 2.70808 mm, 충돌 형상 하단은 약 1 mm였다. 과거 손 접촉 시험은 메시 기준 1 mm를 직접 적용해 약 0.708 mm가 겹칠 수 있었다. 이번 시험은 지지판에서도 학습 배치 함수를 호출했다. YCB의 접촉 탐색 거리 5 mm는 유지했다.

**2,048개 환경의 초기 2초** 동안 영벡터 행동을 주고 자동 리셋을 막았다. 시드 117, 15,000회차 배치 수준에서 활성 물체는 30,687개였다. 이 중 1,526개 환경에 Mustard 3,135개가 있었다. 리셋 시드, 사용 슬롯, 역할, 배치 자세, 접근 영역을 대조했다. 모든 시험에서 Mustard의 5° 초과 기울기와 낙하는 각각 0건이었다. [선반별 통계](shelf.csv)

### 별도로 재현한 선반 통과

| Mustard 볼록체 | 선반 아래 바닥 | 환경 ID 설정 | 1 m 미만으로 내려간 물체 | 해당 환경 |
|---:|---|---|---:|---:|
| 32 | 공용 평면 | 기본 | 3,020 | 1,818 |
| 16 | 공용 평면 | 기본 | 0 | 0 |
| 32 | 환경별 상자 | 4비트 | 3,020 | 1,818 |
| 32 | 환경별 상자 | 8비트 | 0 | 0 |
| 24 | 환경별 상자 | 8비트 | 0 | 0 |
| 16 | 환경별 상자 | 8비트 | 0 | 0 |

32개 원본의 공용 평면과 환경별 4비트에서 같은 환경의 같은 슬롯 3,020개가 떨어졌다. 첫 종료 판정은 0.06초에 `object_drop`이었다. 리셋을 보류하자 0.11초에 높이 1 m 아래로 내려갔고 2초 시점의 높이 중앙값은 약 0.70 m였다. 캔 1,424개, 머그 1,273개, 컵 302개, 일반 병 21개였으며 Target 214개와 Blocker 225개가 포함됐다. [슬롯별 집계](slots.csv)에서 환경 번호가 16의 배수가 아니면서 0부터 센 슬롯 번호가 3·6·13·20·23인 사용 물체가 전부 이 집합에 해당했다.

환경별 바닥에서 `physxScene:envIdInBoundsBitCount`만 4에서 8로 바꾸자 같은 원본에서 재현되지 않았다. 공용 바닥의 초기 두 시험은 설정값을 별도로 읽기 전이어서 기본으로 표시했다. 16개 형상에서 문제가 사라진 현상만으로 Mustard가 원인이라고 판단할 수 없다. 이 결과는 특정 배치 한 묶음에서의 재현이며 학습 전체 발생률은 미측정이다. [과거 기록](../TRAINING_LOG.md#L4766)에서는 8비트와 공용 평면을 조합하면 일부 환경에서 선반 자체가 떨어졌다. 이번에는 환경별 상자에서만 8비트를 시험했다.

## 손이 닿을 때 달라지는가

![동일한 밀기와 손 펴기 명령에서의 기울기 추이](contact.png)

실제 손과 OSC 제어기로 400 × 400 mm 고정 지지판에서 각 형상을 시험했다. 손바닥 기준 위치 45–75 mm를 5 mm 간격으로, 상대 회전은 0°, ±15°, ±45°, 90°로 바꿨다. 매번 같은 환경 ID, 초기 손과 물체 자세, 질량 603 g, 제어 목표와 피드백 법칙을 썼다. 반력과 자세가 달라지면 실제 wrench도 달라진다. 손을 편 밀기는 5.6초, 감싸기는 6–8초 유지 후 8–9.5초 손을 펴고 10.3초까지 기록했다. 정책과 학습 종료 처리는 사용하지 않았다.

기울기가 80° 이상이면 전도로 집계했다. 물체 원점이 지지판의 XY 경계를 벗어나거나 100 mm 넘게 내려간 시점부터는 자유 낙하 중 회전을 제외했다. **신규 전도**는 원본 두 번 모두 전도와 이탈이 없었던 62개 자세에 한정했다. 원본을 별도 프로세스에서 반복했을 때 84건의 물체 위치와 쿼터니언 기록이 전 구간 일치했다.

| 볼록체 수 | 감싸기 전도 / 42 | 밀기 전도 / 42 | 전도 또는 이탈 / 84 | 신규 전도 / 62 | 신규 이탈만 / 62 | 기존 전도·이탈이 사라진 자세 / 22 |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 15 | 4 | 22 | 0 | 0 | 0 |
| 24 | 18 | 5 | 26 | 5 | 1 | 2 |
| 16 | 15 | 8 | 26 | 8 | 0 | 4 |
| 8 | 18 | 6 | 26 | 9 | 0 | 5 |

감싸기에서 새로 넘어진 경우는 모두 손을 펴기 시작한 뒤였다. 70 mm, −15°에서 원본은 최대 13.13°까지 기울었다가 돌아왔고 24개와 8개는 각각 9.09초, 9.10초에 80°를 넘었다. 75 mm, 0° 밀기에서 원본은 2.08°까지 기울었고 16개는 4.18초에 넘어졌다. 이 두 조건은 전도 전에 지지판을 벗어나지 않았다. [자세별 결과](contact_trials.csv) · [행동별 집계](contact.csv) · [원본 두 번과의 대조](paired.csv) · [그림 데이터](examples.csv)

![병목 단면 변화와 높이별 외곽 확장량](geometry.png)

높이 138.4–191.3 mm에서 0.1 mm마다 단면을 구하고 1° 간격의 360개 방향으로 가장 바깥 점이 얼마나 더 나오는지 측정했다. 32개 대비 최대 돌출은 24개에서 3.92 mm, 16개에서 5.05 mm, 8개에서 6.65 mm였다. 24개의 체적 IoU는 99.945%여도 일부 손가락 접촉 위치는 달라질 수 있다. 이 거리는 관통 깊이를 뜻하지 않는다. 강제 감싸기에서는 원본도 최대 33.72 mm의 국소 침투가 보고됐다. 접촉점 위치와 관성 변화, 솔버의 영향을 분리하지 않았으므로 형상 팽창만으로 전도를 설명할 수 없고, 위 수치를 실제 정책의 전도율로 해석할 수 없다.

## 대기 물체와 충돌 검사 비용

[대기 위치](../../src/contact_manipulation_symmetric/contact_manipulation_symmetric/config/ur5e/scene.py#L106)는 높이 4.0 m와 4.4 m의 320 mm 간격 격자다. [중력 상쇄](../../src/contact_manipulation_symmetric/contact_manipulation_symmetric/config/ur5e/scene.py#L1575)는 낙하를 막는다. 사용 마스크가 꺼져도 동적 강체와 충돌 형상은 PhysX에 남는다. 전체 풀 81,920개 중 이 배치에서 대기한 물체는 51,233개였고, 그중 Mustard는 5,057개였다.

PhysX는 공간적으로 겹칠 수 있는 후보를 좁힌 후 형상끼리 정밀 검사한다. 실제 접촉이 있으면 접촉 제약을 풀어 반력을 계산한다. 서로 멀리 둔 대기 물체는 접촉을 만들지 않아도 형상 경계 관리와 후보 선별 비용이 들 수 있다. [NVIDIA 성능 가이드](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/guides/physics-performance.html#collision-geometry-choice) · [PhysX 쌍 집계 정의](https://github.com/NVIDIA-Omniverse/PhysX/blob/main/physx/include/PxSimulationStatistics.h#L229-L242)

32개에서 16개로 바꾸면 대기 병에서 80,912개, 사용 병에서 50,160개 형상이 줄어든다. 그러나 아래 조건에서 정밀 검사에 도달한 쌍의 평균은 0.046%만 감소했다. 장면 전체 통계여서 대기 물체의 기여도만 분리할 수 없다. [이전 공용 평면과 환경별 상자 비교](../independent_resets_20261215/pool_cost.md)에서 정밀 검사 쌍이 크게 감소한 것은 별도 조건이며, 대기 물체만의 효과로 볼 수 없다.

| 볼록체 수 | 정밀 검사 쌍 | 물리 1회 (ms) | 제어 1회, 리셋 없음 (ms) | 제어 1회, 매번 13환경 리셋 (ms) | GPU 사용량 (MiB) |
|---:|---:|---:|---:|---:|---:|
| 32 | 128,183 | 43.41 | 120.31 | 172.15 | 8,747 |
| 24 | 128,184 | 43.70 | 120.92 | 173.06 | 8,469 |
| 16 | 128,124 | 42.34 | 118.05 | 173.29 | 8,288 |

세 조건 모두 환경별 바닥과 8비트를 썼고 워밍업 중 추가 리셋이 없었다. 리셋 수는 예정한 624회와 일치했다. 물리 시간과 정밀 검사 쌍은 12스텝짜리 별도 프로파일 6구간에서, 제어 시간은 8스텝씩 6구간에서 평균했다. GPU 사용량은 부분 리셋을 마친 시점의 장치 전체 값이다. 16개에서 물리 시간은 약 2.5% 감소했으나 부분 리셋 포함 시간 차이 1.14 ms는 구간별 표준편차 10.88–13.35 ms보다 작다. 조건당 한 프로세스이며 PPO와 정책 추론은 제외했다. 공용 바닥의 `speed32`는 워밍업 리셋만 6,952회라 비교에서 제외했다. [평균과 표준편차](speed.csv) · [구간별 원자료](blocks.csv)

## 재현 방법

저장소 루트에서 Isaac Lab 파이썬 환경을 사용한다. 원시 결과 경로에 같은 파일이 없어야 한다. 기존 결과로 그림만 다시 만들 때는 마지막 두 명령만 필요하다.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=outputs/mustard_1216
tests=src/contact_manipulation_symmetric/tests
doc=docs/mustard_20261216
mkdir -p "$out"
sim=(--headless --device cuda:0)
pool=(--native-only --num_envs 2048 --iteration 15000 --seed 117 --pool-size 40 --forced 13 --steps 8 --repeats 3 --profiles 3)
python "$tests/probe_mustard_shapes.py" "${sim[@]}" --limits 32 24 20 16 12 8 4 --output "$out/cooked.npz"
python "$doc/geometry_check.py" --cooked "$out/cooked.npz"
for n in 32 16 8 24 32repeat ; do
    python "$tests/probe_ycb_contacts.py" "${sim[@]}" --mustard-only "${n%repeat}" --output "$out/grasp$n"
done
python "$tests/probe_pool_cost.py" "${sim[@]}" "${pool[@]}" --mustard-hulls 32 --output "$out/speed32.jsonl"
for n in 32 16 ; do
    python "$tests/probe_pool_cost.py" "${sim[@]}" "${pool[@]}" --mustard-hulls "$n" --mustard-settle --output "$out/shelf$n.jsonl"
done
pool+=(--mustard-settle --profile-after-settle --local-floor)
python "$tests/probe_pool_cost.py" "${sim[@]}" "${pool[@]}" --mustard-hulls 32 --output "$out/shelf32_local.jsonl"
for n in 32 16 24 ; do
    python "$tests/probe_pool_cost.py" "${sim[@]}" "${pool[@]}" --mustard-hulls "$n" --env-bits 8 --output "$out/shelf${n}_local8.jsonl"
done
python "$doc/evaluate.py"
python "$doc/geometry_check.py"
python "$doc/plot_examples.py"
```
