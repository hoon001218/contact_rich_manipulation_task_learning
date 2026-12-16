# Symmetric의 관측, 행동 및 장면 전이

2026-12-16 기준 `261215` 브랜치의 `contact_manipulation_symmetric` 기본 학습 설정을 정리했다. 실행 옵션으로 설정을 바꾸면 해당 런의 `params/env.yaml`과 `params/agent.yaml`을 우선한다.

[전체 MDP와 보상·성공·종료 수식](SYMMETRIC_MDP.md)

## 1. 정책이 볼 수 있는 정보

시뮬레이터는 현재 물체 자세와 속도, 접촉 상대, 초기 배치와 보상 계산용 영역을 알고 있다. 정책은 초기 전방 시야에서 얻은 장면과 최근 두 시점의 로봇 측정값으로 행동을 결정한다. 따라서 실제 정책의 의사결정 문제는 **부분 관측**이다. Actor와 Critic은 같은 286차원 관측을 사용하고 각자 별도 가중치를 학습한다.

$$
o_t=[B_{0\to t},\,S_{0\to t},\,h_t,\,h_{t-1}]
\in\mathbb R^{100+54+66+66}.
$$

| 구성 | 차원 | 값 |
|---|---:|---|
| 물체 $B_{0\to t}$ | 10 × 10 | 관측 OBB의 중심 3, 쿼터니언 4, 세 축의 전체 길이 3 |
| 빈 공간 $S_{0\to t}$ | 6 × 9 | 선반 바닥 직사각형의 중심 3, 중심에서 폭과 깊이 방향 변까지의 벡터 각 3 |
| 현재와 직전 이력 $h_t,h_{t-1}$ | 2 × 66 | 관절, 말단 자세, 힘·토크, 촉각, 직전 전이에 사용한 행동 |

### 장면 관측

`actor_vision_update_interval=0`이므로 리셋 때 얻은 형상을 보존한다. 매 스텝 현재 F/T 센서 프레임 $E_t$에서 그 형상을 다시 표현한다. 로봇 베이스 기준 센서 위치와 회전이 $(p_t,R_t)$일 때 초기 관측 중심 $c_0$, OBB 회전 $Q_0$, 빈 공간의 반변 벡터 $v_0$는 다음과 같이 변환된다.

$$
c_t^E=R_t^\top(c_0-p_t),\qquad Q_t^E=R_t^\top Q_0,\qquad v_t^E=R_t^\top v_0.
$$

즉 손목이 회전하면 관측값도 바뀐다. 반면 손목을 고정하고 물체만 이동시키면 기본 설정에서는 해당 물체의 시각 관측값이 그대로다. 위치와 길이는 m, 쿼터니언 순서는 $(w,x,y,z)$다.

- **물체**는 슬롯 0에 Target, 1에 Blocker를 배정한다. 나머지는 관측된 두 역할 중 더 가까운 OBB 중심까지의 거리순으로 최대 8개를 선택한다. 미관측 역할과 남는 슬롯은 0으로 채우고 그래프에서 제외한다.
- **빈 공간**은 초기 깊이 영상으로 확인한 선반의 빈 셀을 서로 겹치지 않게 직사각형으로 나눈다. 분할할 때는 짧은 변을 우선한다. 관측된 Blocker의 바닥 면적 이상인 사각형 중 면적순으로 최대 6개를 남기고, 동률이면 Blocker에 가까운 것을 우선한다. 이 영역은 정책의 시각 정보다. 배치 생성기가 예약한 Relocation 영역은 관측에 직접 제공하지 않으며, 면적 기준만으로 경로의 통과 가능성이 보장되지는 않는다.

### 로봇 측정값 한 시점

| 항목 | 차원 | 입력 규칙 |
|---|---:|---|
| 독립 관절 위치와 속도 | 12 + 12 | 팔 6축, 손 6축 순서로 $q/\pi$, $\dot q/2$ |
| F/T 센서 프레임 자세 | 7 | 로봇 베이스 기준 위치와 쿼터니언 |
| F/T 관측 | 6 | 센서 반력을 범위 제한·양자화한 후 손의 중력·관성 하중을 빼고 축별 측정 범위로 나누어 $[-5,5]$로 제한 |
| 촉각 | 17 | 각 패드의 순접촉력 크기가 0.01 N을 초과하면 1, 이하면 0. 접촉 상대의 ID는 포함하지 않음 |
| 직전 행동 | 12 | 직전 전이를 일으킨 명령을 아래의 축별 범위로 제한한 정책 출력 단위의 값 |

리셋 직후 현재 이력의 F/T와 직전 행동은 0, 촉각은 측정 전을 뜻하는 −1이다. 직전 이력 전체는 0으로 채운다. 모델은 유효하지 않은 촉각과 이력을 0으로 마스킹한 뒤 입력한다.

[관측 구성](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/observations.py) · [센서](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/sensors.py) · [빈 공간 분할](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/initial_free_space.py) · [전이 및 이력 갱신](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/events.py)

## 2. 그래프와 정책 출력

물체와 공간은 하나의 그래프 안에서 64차원 노드로 인코딩되고 두 차례 메시지를 교환한다. 물체 간에는 상대 위치와 크기 차이를, 물체와 공간 사이에는 상대 위치·최근접점·축별 간격·겹침·여유 폭을, 공간 간에는 상대 배치와 인접 여부·공유 경계 길이 등을 사용한다.

기본 `attention`은 갱신된 Target과 Blocker 특징을 합쳐 두 개의 질의를 만든다. 각 질의는 **모든 유효 물체와 공간 노드**에서 가중합 64차원을 얻는다. 두 결과에 로봇 이력 132차원을 붙여 260차원을 MLP에 전달한다.

| 설정 | 원 관측 | 장면 요약 | 이력 포함 MLP 입력 |
|---|---:|---:|---:|
| 기본 `max_spaces=6` | 286 | 128 | 260 |
| `--space_attention`으로 공간 전용 질의 추가 | 286 | 192 | 324 |
| `env.max_spaces=0`으로 물체만 사용 | 232 | 128 | 260 |

두 모델의 MLP 은닉층은 256, 128이고 활성화 함수는 ELU다. Actor는 12축 평균 $\mu_\theta(o_t)$를, Critic은 가치 $V_\phi(o_t)$를 출력한다. 학습 중 행동은 대각 가우시안에서 추출한다. 표준편차는 축별로 1에서 시작해 학습되며 상태에 무관하다.

$$
a_t\sim\mathcal N(\mu_\theta(o_t),\operatorname{diag}(\sigma^2)),\qquad
a_t=[a_t^{\rm arm},a_t^{\rm hand}]\in\mathbb R^{12}.
$$

[모델과 마스킹](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/config/ur5e/agents/model.py) · [물체·공간 그래프](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/config/ur5e/agents/space_graph.py)

## 3. 행동에서 물리 명령으로

RSL-RL 래퍼의 `clip_actions=None`은 정책 샘플을 그대로 환경에 전달한다. 물리 명령은 팔과 손의 각 행동 처리기에서 제한한다.

| 채널 | 정책 출력 단위의 포화 경계 | 물리 명령 범위 |
|---|---|---|
| $F_x,F_y,F_z$ | ±20, ±20, ±36 | ±200, ±200, ±360 N |
| $M_x,M_y,M_z$ | 각 ±8 | 각 ±8 N·m |
| 엄지 1·2, 검지·중지·약지·소지 | 각 ±2 | 각 독립 관절의 연동 가능 각도 구간 |

**팔**은 F/T 센서 원점을 기준으로 절대 힘과 토크를 명령한다. $s=(10,10,10,1,1,1)$, $b=(20,20,36,8,8,8)$일 때

$$
w_t=s\odot\operatorname{clip}(a_t^{\rm arm},-b,b).
$$

OSC는 이 명령을 센서 링크 질량중심 기준으로 변환한 뒤 자코비안 전치와 중력 보상으로 관절 토크를 산출한다. 힘 피드백과 영공간 제어는 사용하지 않는다. 팔 구동기의 토크 한계는 어깨·팔꿈치 세 축 각각 150 N·m, 손목 세 축 각각 28 N·m다. 물리 엔진의 팔 속도 한계는 각각 3.14, 6.28 rad/s이고, 에피소드 과속 판정 기준은 별도로 적용된다.

**손**은 독립 관절 $j$의 허용 범위 $[l_j,u_j]$에 절대 목표 각도를 매핑한다.

$$
q_j^\star=l_j+\frac{u_j-l_j}{2}
\left[1+\operatorname{clip}(0.5a_{t,j}^{\rm hand},-1,1)\right].
$$

초기 자세는 여섯 명령이 모두 0일 때의 관절별 중간 각도다. URDF 연동식으로 12개 관절 목표를 만들고 implicit PD로 구동한다. `events.hand_action_limits`는 시작 시 이 매핑에 쓰이는 한계를 설정한다. 보상 항의 활성 여부와 독립적이다.

[행동 처리기](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/config/ur5e/ur5e_env_cfg.py) · [구동기와 초기 자세](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/config/ur5e/scene.py)

## 4. 시간 전이와 독립 리셋

물리 스텝은 10 ms(100 Hz), `decimation=2`다. 20 ms(50 Hz)마다 한 번 행동을 뽑고 두 물리 스텝 동안 같은 목표를 사용한다. OSC는 각 물리 스텝의 로봇 상태로 토크를 계산한다. 에피소드의 기본 제한은 8초, 즉 정책 400스텝이다. 학습 시작 시에는 `init_at_random_ep_len=True`로 첫 에피소드의 시간 카운터를 무작위로 분산한다.

학습과 일반 재생에서는 종료된 환경만 독립적으로 새 장면을 생성한다. 리셋 때 해당 환경의 시간 카운터와 이력이 초기화된다. 다른 환경의 진행 시간과 장면은 유지된다. 다중 시점 촬영용 `play_multiview.py`는 한 장면을 재시도할 수 있도록 독립 장면 리셋을 끈다.

- 환경당 물체 풀은 10종 × 4개로 총 40개다. 활성 물체는 최대 15개이며, 미사용 물체는 작업 영역 밖에 두고 중력을 보상한다. 활성 물체 수와 정책의 물체 관측 슬롯 수는 다르다.
- `main` 배치는 선반 지지면 위 1 mm 유격으로 시작한다. 물체별 정지 마찰계수는 0.25–0.40 범위에서 미리 뽑은 128개 값 중 하나로 배정하고 동마찰계수는 그 80%다. 손과 물체의 접촉은 정지 0.80, 동 0.64다.
- 장면마다 로봇의 초기 팔 자세는 IK로 찾고 충돌 검사를 수행한다. 초기 비전과 로봇 이력을 새 장면에 맞춰 다시 설정한다.

### 기본 장면 커리큘럼

쉬움·중간·어려움은 처음부터 각각 1/3의 확률로 추출한다. 각 난이도 안에서 아래 조합을 균등하게 뽑고 가까운 경계의 좌우도 무작위로 정한다. 직접은 옆으로 바로 옮길 공간이 있는 경우, 전방은 앞쪽 빈 공간을 이용해야 하는 경우다.

| 난이도 | 가능한 조합 (가까운 경계, 반대쪽 경계) |
|---|---|
| 쉬움 | (직접, 직접), (직접, 전방), (직접, 막힘) |
| 중간 | (전방, 직접), (전방, 전방), (전방, 막힘), (막힘, 직접) |
| 어려움 | (막힘, 전방) |

변하는 것은 배치할 **물체 수**다. $k$를 재개 시점까지 포함한 누적 정책 스텝 수를 36으로 나눈 값으로 둔다. 리셋마다 초기 주변 물체 수 $n$을 5, 6, 7 중 균등하게 뽑는다. 경로 제약을 만드는 물체도 여기에 포함된다. 필수 배치 수 $N_{\rm fixed}$에는 Target과 Blocker가 포함된다.

$$
p=\operatorname{clip}\!\left(\frac{k-5000}{10000},0,1\right),\quad
N_0=\max(N_{\rm fixed},2+n),\quad
N_{\rm requested}=N_0+\lfloor p(15-N_0)\rfloor .
$$

따라서 처음에는 총 7–9개를 기본으로 하며, 5,000 iteration부터 늘려 15,000에서 총 15개를 요청한다. 이미 진행 중인 장면은 그대로 둔다. 일반 재생에서는 체크포인트의 진행도에서 커리큘럼을 고정한다. `scene_layout_mode="rollback"`은 별도의 과거 배치 규칙이다.

[환경 기본값](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/shelf_manipulation_env_cfg.py) · [물체 풀](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/config/object_pool.py) · [마찰](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/materials.py) · [커리큘럼](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/curriculums.py) · [배치 조합](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/placement/rules.py)

## 5. PPO 기본값

한 iteration에서 환경당 36스텝(시뮬레이션 시간 0.72초)을 수집한다. 이 수집 구간은 에피소드의 시작·끝과 독립적이다.

| 설정 | 기본값 |
|---|---|
| 최대 iteration / 체크포인트 주기 | 90,000 / 50 |
| 업데이트 epoch / 미니배치 수 | 8 / 4 |
| 할인율 / GAE $\lambda$ | 0.95 / 0.95 |
| PPO 비율 클리핑 / 가치 손실 클리핑 | 0.2 / 사용 |
| 가치 손실 계수 / 엔트로피 계수 | 1.0 / 0.01 |
| 초기 학습률 / 목표 KL | 0.001 / 0.02, 적응형 학습률 |
| 최대 그래디언트 노름 / 이동 통계 기반 관측 정규화 | 1.0 / 사용 안 함 |

[학습 진입점](../src/contact_manipulation_symmetric/scripts/train.py) · [PPO 설정](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/config/ur5e/agents/rsl_rl_ppo_cfg.py)
