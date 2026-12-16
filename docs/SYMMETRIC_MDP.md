# Symmetric의 MDP 정식화

2026-12-16 · 브랜치 `261215` · UR5e와 오른손을 사용하는 기본 학습 환경

**목표는 Target과 선반을 보호하면서 Blocker를 옮겨 Target의 접근 영역을 확보하는 것이다.** 정책에는 손의 접촉과 빈 공간 쪽 이동을 유도하는 보상이 주어진다. 훈련 중 유효 성공은 Blocker가 접근 영역에서 빠졌는지와 장면이 유효한지로 판정한다. 목적지에 도착했는지, 몇 개의 패드로 조작했는지, 손을 뗐는지는 성공의 필수 조건에 들어가지 않는다.

[관측·행동·배치·PPO 세부 명세](SYMMETRIC_MDP_OBSERVATION_ACTION.md) · [기본 설정](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/shelf_manipulation_env_cfg.py) · [로봇 설정](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/config/ur5e/ur5e_env_cfg.py)

## 1. 의사결정 문제

제어 전이 $t$에서 정책은 $o_{t-1}$을 받아 $a_t$를 출력한다. 물리 스텝 두 번이 끝난 후 $s_t$에서 성공과 종료를 검사하고, 보상 $r_t$를 계산한 뒤 종료된 환경만 새 장면으로 리셋한다. 최대화하는 목적함수는 다음과 같다.

$$
J(\theta)=\mathbb E_{\pi_\theta,P,\rho_0}
\left[\sum_{t=1}^{T}\gamma^{t-1} r_t\right],
\qquad \gamma=0.95,\quad T\le400.
$$

| 구성 | 기본 학습 설정 |
|---|---|
| 상태 $s_t$ | 로봇과 물체·선반의 물리 상태, 역할과 활성 마스크, 접촉·센서 상태, 초기 기준 자세와 영역, 직전 명령·패드별 접촉·진행량, 관측 이력과 경과 시간. 커리큘럼의 전역 스텝이 초기 분포와 시간 비용을 결정한다. |
| 초기 분포 $\rho_0$ | 매 환경이 리셋될 때 해당 장면을 새로 생성한다. 쉬움·중간·어려움은 각 1/3이다. 초기 총 7–9개를 기본으로 5,000–15,000 iteration 동안 물체 수를 최대 15개까지 늘린다. 손은 행동 0에 대응하는 자세로 시작한다. |
| 관측 $o_t$ | Actor와 Critic 모두 286차원이다. 초기 관측 물체 OBB $10\times10$, 빈 공간 $6\times9$, 현재·직전 로봇 측정값 $2\times66$을 사용한다. 장면 형상은 현재 F/T 센서 좌표계로 다시 표현한다. |
| 행동 $a_t$ | 가우시안 정책의 12차원 출력이다. 앞 6축은 OSC 힘·토크 명령, 뒤 6축은 손 관절 위치 명령이다. 손 행동은 관절별 $[-2,2]$에서 포화된다. |
| 전이 $P$ | 물리와 OSC는 100 Hz, 정책은 50 Hz다. 한 제어 전이는 $\Delta t=0.02$ s이다. 정상 에피소드는 최대 8초이며 학습 첫 에피소드의 시간 카운터는 환경별로 분산한다. |

정책은 초기 시야에 가려진 물체의 실제 위치, 조작 후의 최신 물체 자세, 패드가 닿은 상대의 ID를 직접 보지 못한다. 따라서 시뮬레이터의 상태 전이는 MDP로 기술하고 정책이 푸는 문제는 부분 관측 문제로 해석한다. 보상과 종료 계산에는 관측 슬롯 밖의 활성 물체도 사용한다.

## 2. 공간과 접촉의 정의

**Access region** $\mathcal A$는 초기 Target의 좌우 중심을 기준으로 한다. 기본 배치에서 폭은 Target의 시각 형상 투영 폭과 202 mm 중 큰 값에 좌우 10 mm씩 더한 값이다. 보상과 성공 판정에서는 이 영역을 선반 앞에서 뒷벽까지 연장한다. $A_t$는 Blocker의 3차원 OBB를 XY로 투영한 볼록 다각형과 $\mathcal A$의 교집합 면적이다. $A_0$는 해당 리셋의 초기값이다.

**Relocation region** $\mathcal R$은 초기 배치에서 예약한 측면 목적지들과 각 목적지에서 선반 앞까지의 통로를 합친 고정 영역이다. $d_t$는 Blocker 중심의 XY 위치에서 $\mathcal R$까지의 최단 직선거리다. 중심이 영역 안에 들어가면 0이다. 물체 전체의 수용 가능성이나 우회 경로 길이를 매 스텝 다시 계산하지 않는다. 초기 비전에서 검출한 빈 공간 노드와 보상용 $\mathcal R$은 생성 방법이 다르다.

**접촉**은 17개 패드 각각에서 유효한 Blocker 전용 접촉력 크기가 0.01 N을 넘을 때 $b_{i,t}=1$로 둔다. $n_t=\sum_i b_{i,t}$는 현재 접촉 개수다. 리셋 직후 $b_{i,0}=0$이다. 관측에는 상대를 구분하지 않은 이진 접촉이 들어간다.

[배치와 폭](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/placement/layout_generator.py) · [목적지와 전방 통로](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/placement/sampling.py) · [투영과 전이 이력](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/events.py) · [접촉 센서](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/sensors.py)

## 3. 스텝 보상

아래에서 $[x]_+=\max(x,0)$이다. Isaac Lab이 각 항에 가중치와 제어 주기를 한 번씩 곱한다. 총 12항 중 시간 비용은 학습 진행도에 따라 가중치가 달라진다.

$$
\begin{aligned}
r_t=\Delta t\big[&
5D_t+N_t+3H_t+30C_t+75R_t\\
&-0.5(I_{\rm shelf}+I_{\rm target}+V_{\rm other}+P_{\rm tilt})\\
&-0.03(P_{\rm rate}+P_{\rm vel})-\lambda_k I_{\rm time}\big].
\end{aligned}
$$

### 3.1 접근과 접촉 형성

- **Blocker distance** $D_t=\frac1{17}\sum_i e^{-10\delta_{i,t}}$. $\delta_{i,t}$는 패드 중심에서 현재 Blocker의 입체 OBB까지의 거리(m)다. 경계와 내부에서 0이다.
- **Normal alignment** $N_t=\frac1{12}\sum_{i\notin\mathrm{tips}}\exp[-\alpha(1-\cos\theta_{i,t})]$, $\alpha=\ln 2/(1-\cos45^\circ)$. $\theta_{i,t}$는 패드 외향 법선과 패드 중심에서 Blocker 중심을 향하는 벡터 사이의 각도다. 손끝 5개를 제외한다. 정렬 시 1, 45°에서 0.5이며 접촉 이전부터 지급한다.
- **Contact hold** $H_t=\sum_i b_{i,t}(0.5+0.5b_{i,t-1})$. 같은 패드의 연속 접촉은 1, 새 접촉은 0.5다. 유지 여부는 제어 샘플 두 개를 비교한다. 한 패드를 잃고 다른 패드가 닿으면 새 패드로 계산한다.

세 항은 현재 성공 여부와 Target 보호 여부에 따라 최대값으로 대체하거나 차단하지 않는다. 유효한 접촉과 실제 기하로 계산한다.

### 3.2 재배치 진행

$$
Q_t=1-\frac{A_t}{A_0},\qquad C_t=n_t[Q_t-Q_{t-1}]_+ ,
$$

$$
R_t=n_t\,\operatorname{clip}\left(
\frac{d_{t-1}-d_t}{4.0\,\mathrm{m/s}\cdot\Delta t},0,1\right).
$$

두 항 모두 현재 패드 수 $n_t$를 곱한다. 새 접촉도 1개로 세며 별도의 연속 접촉 조건이 없다. 접촉이 없을 때도 비교 기준은 매 스텝 갱신한다. 이전의 비접촉 이동에 대한 보상이 다음 접촉 시점에 누적되어 지급되지는 않는다.

- 초기 면적이 $10^{-12}\,\mathrm{m}^2$ 이하이거나 무효이면 Clearance 개선 보상은 0이다. 유효한 $Q_t$는 초기보다 더 가리면 음수가 될 수 있다. 양의 개선량에는 별도의 상한이 없다.
- Relocation의 기준 거리는 80 mm다. 비교할 유효 영역이 없거나 연속 두 시점의 거리가 유효하지 않으면 진행 보상은 0이다.
- 두 항 모두 한 번 멀어졌다가 다시 개선하면 같은 구간에서도 보상이 생긴다. 에피소드 최고 기록의 갱신만 보상하는 방식과 차이가 있다.

예를 들어 패드 2개로 초기 겹침 면적의 10%만큼 줄이고 목적지에 4 mm 접근한 스텝은 Clearance $0.02\times30\times2\times0.10=0.12$, Relocation $0.02\times75\times2\times4/80=0.15$를 준다. 두 패드가 직전에도 닿아 있었다면 Contact hold는 추가로 $0.02\times3\times2=0.12$다.

### 3.3 장면 교란, 자세, 동작 비용

| 항목 | 가중치를 곱하기 전 값 |
|---|---|
| Shelf collision, Target collision | 각각 초기 링크 위치로부터 5 mm 초과, 초기 방향으로부터 1° 초과, 질량중심 선속력 5 mm/s 초과, 각속력 0.05 rad/s 초과 중 하나라도 성립하면 $I=1$이다. 현재 자세나 속도에 NaN 또는 무한대가 포함돼도 1로 둔다. |
| Object collision | Target과 Blocker를 제외한 각 활성 물체의 OBB 꼭짓점 8개 속력 평균을 물체별로 **합산**한 $V_{\rm other}$다. 단위는 m/s다. |
| Object stability | $P_{\rm tilt}=1-\exp(-\ln 2\,[\theta_B-5^\circ]_+/45^\circ)$이다. $\theta_B$는 선반 기준 Blocker의 직립축 기울기다. 코드에서는 음의 값을 반환하고 $+0.5$를 곱한다. |
| Motion action rate | $P_{\rm rate}=\lVert\bar a_t-\bar a_{t-1}\rVert_2^2$이다. 두 명령을 각각 실제 포화 경계로 자른 후 정책 출력 단위에서 12축을 합산한다. |
| Motion joint velocity | $P_{\rm vel}=\sum_{j=1}^{12}\dot q_j^2$이다. UR5e 6축과 독립 손 관절 6축이 모두 포함된다. |

주변 물체 $j$의 중심 속도를 $v_j$, 각속도를 $\omega_j$, OBB 중심에서 꼭짓점 $l$까지의 벡터를 $u_{jl}$로 두면

$$
V_{\rm other}=\sum_{j\ne B,T}\frac18\sum_{l=1}^{8}\|v_j+\omega_j\times u_{jl}\|_2.
$$

세 collision 항 모두 물체의 동작 결과를 측정한다. 정지한 Target을 살짝 건드려도 임계치 이내면 Target 비용은 0일 수 있다. 주변 물체는 로봇이 직접 건드리지 않아도 움직이면 비용이 발생한다.

### 3.4 시간 비용

$S_t$를 현재 유효 성공, $F_t$를 시간 제한을 제외한 실제 종료로 두면 $I_{\rm time}=\mathbf 1[\neg S_t\land\neg F_t]$이다. 기본 학습에서는 $\lambda_k$가 0으로 시작한다. 90,000 iteration의 절반인 45,000회(환경당 1,620,000 제어 스텝)를 채운 뒤 처음 처리되는 리셋에서 전역 가중치가 0.3으로 전환된다. 이후 미완료 상태로 계속 진행하는 비용은 스텝당 0.006이다.

성공 중에는 기다리는 시간에 대한 비용을 면제한다. 성공을 잃으면 다음 판정부터 다시 부과한다. 실패 종료 스텝도 면제되며 시간 제한만 발생한 경우에는 자동 면제되지 않는다. 일반 재생에는 학습용 시간 비용 일정을 적용하지 않는다.

[보상 함수](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/rewards.py) · [보상 적분](../IsaacLab/source/isaaclab/isaaclab/managers/reward_manager.py) · [학습 일정](../src/contact_manipulation_symmetric/scripts/train.py)

## 4. 종료와 유효 성공은 어떻게 다른가

| 등록된 조건 | 발생 기준 | 처리 |
|---|---|---|
| hand_velocity | UR5e 6축 중 하나라도 속력 1 rad/s 초과 | 즉시 종료 |
| object_drop | 활성 물체 중 하나라도 월드 링크 원점 높이 1.04 m 미만 또는 모델별 직립 자세 기준 roll·pitch 중 하나의 절댓값이 0.9 rad 초과 | 즉시 종료 |
| shelf_displacement | 초기 선반 링크 위치에서 10 mm 초과 또는 방향에서 2° 초과 | 즉시 종료 |
| target_displacement | 초기 Target OBB 중심에서 20 mm 초과 또는 방향에서 0.15 rad 초과 | 즉시 종료 |
| time_out | 환경별 에피소드의 정책 스텝 수가 400 이상 | 시간 제한으로 종료 |

신호 이름이 hand_velocity여도 손가락 속도는 이 종료 조건에 포함되지 않는다. Target 교란 비용은 링크 원점과 속도를 보고, Target 이탈 종료는 OBB 중심과 방향을 본다. 각 기준이 측정하는 물리량과 허용 범위가 다르다.

**유효 성공**은 다음 조건이 한 스텝에 동시에 성립한 상태다.

1. 단일 Target이 초기 위치와 방향 허용 범위 안에 있고 Blocker의 겹침 $A_t$가 $10^{-5}\,\mathrm{m}^2$ (10 mm²) 이하다.
2. 모든 활성 물체의 OBB가 선반 지지면의 XY 경계에서 허용 오차 5 mm 이내이고, 충돌 형상 최저점과 지지면의 높이 차가 −5 mm에서 +5 mm 사이다. 충돌 형상 정보가 없으면 OBB 최저점을 사용한다.
3. 활성 물체가 선반 및 환경 기준으로 80° 미만 기울어져 있고 물리 상태와 센서값이 유효하다. 위 네 종류의 즉시 실패도 없어야 한다.

기본 확인 시간은 `success_duration=0`초다. 첫 유효 스텝부터 성공이며 성공 자체로 에피소드가 끝나지 않는다. 시간 제한과 성공은 같은 스텝에 성립할 수 있다. 정착 시간, 정지 속도, 접촉 유지 횟수, 지정 목적지 도착은 추가로 요구하지 않는다.

**학습 로그의 유효 성공률** `Task_Rate/valid_success`는 리셋 직전에 판정한 유효 성공 횟수를 종료된 에피소드 수로 나눈 누적값이다. 중간에 한 번 성공한 뒤 다시 막히거나 실패로 끝나면 분자에 들어가지 않는다. 별도 지표인 `raw_goal_seen`은 1번 조건을 한 번이라도 만족했는지 센다. `unsupported_goal_seen`은 그때 별도의 느슨한 지지 검사에 실패했는지, `goal_and_failure`는 같은 스텝에 실패도 있었는지를 센다. 이 진단은 진행 보상 지급에 관여하지 않는다.

[종료 판정](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/terminations.py) · [집계와 리셋](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/events.py) · [Isaac Lab 실행 순서](../IsaacLab/source/isaaclab/isaaclab/envs/manager_based_rl_env.py)

## 5. 이 설정에서 정책이 받는 신호

- **성공 후** 시간 비용만 면제된다. 나머지 11개 항은 그대로 계산된다. 정지해도 이전에 옮긴 Target의 위치 오차가 남아 있으면 교란 비용이 계속 발생할 수 있다. 가까이 붙잡고 있으면 거리·정렬·접촉 유지 보상이 계속 생긴다. 손을 떼야 한다는 명시적인 유인은 없다.
- **실패한 마지막 전이**에서도 보상은 평가한다. Target 이탈 시에도 거리와 접촉 유지 보상을 실제 측정대로 준다. 과속이나 이탈을 이유로 Clearance와 Relocation을 일괄 삭제하지 않는다. 일회성 성공 보너스와 일회성 실패 비용은 없다.
- **방향 선택**에서 Relocation은 초기 예약 영역으로 접근한 만큼 보상한다. 가장 가까운 영역이 바뀔 수 있고, 접근 영역과의 겹침을 줄이는 방향과 항상 일치하지는 않는다. 초기 관측 노드가 모든 유효 목적지를 포함한다는 보장도 없다.

### 현재 비활성인 선택 사항

성공 즉시 종료는 설정의 주석을 해제해 다시 사용할 수 있다. 손 행동 경계 초과 비용도 별도 함수와 설정 예시를 유지한다. 이 비용을 켜면 손의 원시 행동 6개에서 $\sum_j[|a_{t,j}|-2]_+$에 가중치 −0.02를 적용한다. 시작 시 관절 범위를 설정하는 동명의 이벤트는 항상 별개로 동작한다.

Blocker 자세 유지, 말단의 접근 영역 전방 복귀와 성공 후 3·6·26스텝 접촉 확인은 향후 함께 검토할 실험이다. 이 브랜치에는 해당 구현이 없다. 로컬 `main`의 `4455904`에서 `blocker_pose_hold`와 `eef_access_front`는 가중치 0으로 남아 있다. 그 버전의 접촉 확인은 `finish_contact_confirmation_steps=26`이므로 보상 함수의 `success_confirmation_steps=3`과 구분한다. 기존 다섯 보상을 성공 때 최대로 대체하거나 끄는 실험도 적용하지 않는다.

기본 학습에서는 비활성 특이점 진단용 역행렬, 구형 지지 상실·기울기 타이머, 즉시 성공에 불필요한 연속 성공 카운터를 계산하지 않는다. [멀티뷰 기록](../src/contact_manipulation_symmetric/scripts/play_multiview.py)은 기존 실패 사유 열과 성공 이력을 보존하려고 별도 진단을 켠다. 이 모드는 추가 실패 종료를 활성화하지 않는다.
