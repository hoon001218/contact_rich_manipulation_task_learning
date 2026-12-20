# 관측으로 어떤 접촉을 구분할 수 있는가

[CPU 재계산 코드](observable_wrap.py) · [전체 장면별 집계](observable_wrap_all.csv) · [첫 접촉 구간과 성공한 reset 구간](observable_wrap.csv)

## 현재 로컬 Symmetric의 정보

- [환경 설정](../../src/contact_manipulation_symmetric/contact_manipulation_symmetric/shelf_manipulation_env_cfg.py)의 기본값은 actor_vision_update_interval=0이다. [관측 구성](../../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/events.py)에서 초기 관측 물체와 공간을 현재 손목 F/T 프레임으로 다시 표현한다. Blocker가 이동해도 그 이동은 OBB에 반영되지 않는다.
- [동적 관측](../../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/observations.py)은 현재와 직전 각 66차원이다. 팔과 손의 독립 12축 위치 및 속도, TCP 자세, 손목 합산 F/T, 패드 17개 접촉 여부, 적용 명령 12개가 포함된다. 손의 연동 관절은 목표 각도가 연동되며 실제 각도를 전부 관측하지 않는다.
- [센서 처리](../../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/sensors.py)에서 정책 입력에는 각 패드의 전체 접촉력 벡터 크기가 0.01 N을 넘는지 사용한다. Contact hold 계산에는 별도로 Blocker와의 접촉만 사용한다. 손목 합산 F/T에서 패드별 힘을 유일하게 복원하기는 어렵다.

## 과거 model_88700 녹화의 비교

2026-11-19 학습의 유효 324장면을 사용했다. 장면 시작부터 성공은 최초 확보까지, 실패는 400시점 전체를 포함했다. 재시도도 장면에 포함하고 reset 경계에서는 연속 접촉을 끊었다. 손바닥과 손끝을 제외한 11개 패드 중 동일한 패드가 20 ms 간격 두 번 연속 활성화되면 안쪽 접촉 유지 한 시점으로 집계했다. 그중 하나라도 Blocker 전용 접촉에서도 같은 두 시점에 활성화되면 일치로 집계했다.

| 측정 | 성공 210장면 | 실패 114장면 |
|---|---:|---:|
| 전체 관측 시점 | 20,983 | 45,600 |
| 정책의 최초 촉각 활성 순간 Blocker도 접촉 / 촉각이 활성화된 장면 | 204/210 | 66/72 |
| 첫 촉각 활성부터 최대 10시점의 동일 패드 Blocker 유지 / 관측상 안쪽 유지 | 1,041/1,041 | 153/172 |
| 실제 최초 Blocker 접촉 순간 17개 신호 일치 / 해당 접촉이 있었던 장면 | 210/210 | 67/68 |
| 관측상 안쪽 접촉 유지 | 3,844 | 7,752 |
| 그중 같은 패드의 Blocker 접촉 유지 확인 | 3,768 | 5,815 |
| 확인되지 않은 시점 | 76 (1.98%) | 1,937 (24.99%) |
| 확인되지 않은 시점이 한 번 이상 있었던 장면 | 1 | 10 |

정책이 처음 촉각 신호를 받은 시점은 접촉 상대를 모른 채 선택했다. 282장면 중 270장면에서 그 순간 Blocker 접촉이 있었다. 이때부터 최대 10시점 내에 관측된 안쪽 유지 1,213시점 중 1,194시점에서 같은 패드의 Blocker 접촉 유지가 확인됐다. reset이나 최초 확보에서 집계를 끊었다.

Seed 8828 scene 0013은 안쪽 접촉 유지가 305시점 발생했지만 장면 내내 Blocker 접촉이 기록되지 않았다. 접촉 상대가 구체적으로 무엇이었는지는 이 비교로 알 수 없다. 신호 일치율은 정책이 대상을 식별하는 정확도를 뜻하지 않는다. 반복 관측과 성공 여부에 따른 구간 길이 차이가 있다. 이 값은 현재 서버에서의 빈도나 실패 원인을 추정하지 않는다.

별도 비교로 이전 187개 구간에서 첫 Blocker 접촉 이후 10시점까지 안쪽 접촉을 유지한 107개는 모두 같은 패드의 Blocker 접촉 유지가 있었다. 성공한 reset만 따로 보면 3,031개 유지 시점 모두 일치했다. 이 두 부분집합에는 일부 동일한 장면이 들어가며, 전체 실패 구간에서의 불일치를 놓친다.

## 보상 설계에 주는 의미

정책이 보상값 전체를 복원할 필요는 없다. 같은 관측을 받았을 때 접촉을 유지하며 옮기는 행동과 접촉을 풀어 다시 접근하는 행동이 서로 다른 상황에서 유리하다면 학습 신호가 충돌할 수 있다. 안쪽 접촉 유지를 형성한 손가락 수는 현재와 직전 관측으로 계산할 수 있다. 훈련 때 Blocker 전용으로 제한해 다른 접촉의 보상 획득을 막고, 패드별 반력과 이동 후 교집합 크기는 평가 지표로 먼저 검토한다. 손을 펴고 옆면을 대는 경우에도 안쪽 접촉이 가능하므로 실제 감싸기 여부는 굽힘, 지지 방향, 재배치 진전과 주변 변위를 함께 봐야 한다.

이전 분석의 partial_wrap_contact.csv, 장면별 평가 CSV와 원본 telemetry.h5가 있을 때 저장소 루트에서 재계산한다.

~~~bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" python -B docs/training_comparison_20261220/observable_wrap.py
~~~
