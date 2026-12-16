# Symmetric 보상과 종료 조건 점검

> 이 문서는 2026-12-16 정리 전 코드와 당시 학습의 점검 기록이다. 행 번호는 당시 버전을 기준으로 한다. 변경 후 공식은 [Symmetric MDP](SYMMETRIC_MDP.md)에 정리했다.

2026년 12월 16일에 `261215` 브랜치의 `b4c17ac` 기본 UR5e 태스크와 로컬 학습 `2026-12-16_00-30-17`의 [저장된 환경 설정](../logs/rsl_rl/contact_manipulation_symmetric/2026-12-16_00-30-17/params/env.yaml#L3184), [PPO 설정](../logs/rsl_rl/contact_manipulation_symmetric/2026-12-16_00-30-17/params/agent.yaml#L3)을 대조했다. 별도 실험 태스크나 다른 컴퓨터의 실행 옵션은 이 점검의 범위에서 제외했다.

## 성공 후 실제로 달라지는 보상

[기본 설정](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/shelf_manipulation_env_cfg.py#L114)에는 보상 12개와 종료 조건 5개가 등록된다. 일회성 `terminal`과 성공 즉시 종료는 모두 주석 처리되어 있다. 성공 시 접촉 관련 항목을 최대값으로 대체하거나 끄는 동작, 접촉을 몇 스텝 유지해야 열리는 마무리 단계, Blocker 자세 유지와 말단 복귀 보상은 현재 경로에 없다.

**현재 성공 여부가 바꾸는 보상은 시간 비용 면제다.** [학습 진입점](../src/contact_manipulation_symmetric/scripts/train.py#L78)은 시간 비용을 0으로 설정하고 [가중치 변경 함수](../IsaacLab/source/isaaclab/isaaclab/envs/mdp/curriculums.py#L24)를 등록한다. 새 학습 90,000회, 회당 36스텝, 시작 비율 0.5에서 1,620,000번째 제어 스텝에 도달한 뒤 처음 리셋을 처리할 때 전역 가중치를 −0.3으로 바꾼다. 이때부터 20 ms당 −0.006이다. [현재 성공인 스텝과 실패로 종료되는 스텝](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/rewards.py#L751)은 비용이 0이다. 유효 성공을 잃으면 다시 부과되며 시간 제한만 도달한 경우에는 자동 면제되지 않는다. `time_penalty_start_fraction=None`은 시작부터 설정 가중치를 적용한다.

[기본 play](../src/contact_manipulation_symmetric/scripts/play.py#L68)는 배치 진행도만 복원하고 이 시간 비용 일정을 적용하지 않는다. 초기 체크포인트를 재생해도 기본 −0.3이 적용된다. 정책 추론은 이 보상을 입력으로 받지 않는다.

## 실패가 발생한 스텝의 보상

[Isaac Lab 실행 순서](../IsaacLab/source/isaaclab/isaaclab/envs/manager_based_rl_env.py#L204)는 종료 검사, 보상 계산, 리셋 순이다. [보상 관리자](../IsaacLab/source/isaaclab/isaaclab/managers/reward_manager.py#L145)는 종료된 행의 보상을 일괄 제거하지 않는다.

| 활성 항목 | 지급에 쓰는 조건 |
|---|---|
| [Clearance](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/rewards.py#L343) 및 [Relocation](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/rewards.py#L534) | 현재 Blocker 접촉 패드 수 × 양의 개선량. 새 접촉도 1개로 바로 계산한다. Target 보호, 지지 유효성, 실패 여부를 별도로 검사하지 않는다. |
| [Blocker distance](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/rewards.py#L389) | Target 보호 상태에서만 지급한다. |
| [Contact hold](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/sensors.py#L764) | Target 보호 상태에서 새 패드는 0.5, 직전 스텝부터 닿은 패드는 1을 반영한다. |
| [Normal alignment](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/rewards.py#L168) | 손끝 5개를 제외한 12개에 대해 계산한다. 접촉, Target 보호, 성공 여부를 요구하지 않는다. |

CPU에서 현재 두 진행 보상 함수와 Isaac Lab의 보상 계산을 호출했다. 패드 2개, Clearance 개선 0.10, 목적지까지의 거리 감소 4 mm, 기준 거리 80 mm, 제어 주기 20 ms를 가정했다. 물리 시뮬레이션 없이 접촉 수와 상태값을 주입한 비교다. 시간 비용은 활성화된 후의 값이며 전체 보상 합계와 별개다.

| 입력 상태 | Clearance | Relocation | 시간 비용 |
|---|---:|---:|---:|
| 진행 중 | 0.12 | 0.15 | −0.006 |
| 유효 성공 | 0.12 | 0.15 | 0 |
| 팔 과속 종료 | 0.12 | 0.15 | 0 |
| Target 이탈 종료 | 0.12 | 0.15 | 0 |

이 예제는 실패와 양의 진행 보상이 같은 스텝에 존재할 수 있음을 보여준다. 실제 발생률과 정책이 조기 종료를 선호하는지는 이 예제로 판단할 수 없다. 실패 스텝 지급을 없애거나 기존에 계산하던 지지 조건까지 연결하면 학습 목적이 바뀐다.

## 실제 종료와 진단의 구분

- [활성 종료](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/shelf_manipulation_env_cfg.py#L179)는 환경별 시간 제한, `object_drop`, 선반 이탈, Target 이탈, 팔 과속이다. [과속](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/config/ur5e/ur5e_env_cfg.py#L196)은 UR5e 6축 중 하나라도 절댓값 1 rad/s를 초과하면 발생한다. 속도 비용과 명령 변화 비용은 손 6축도 포함한다. `events.hand_action_limits`는 명령의 관절 범위를 설정하는 시작 이벤트다. 같은 이름의 보상은 꺼져 있다.
- [성공 판정](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/terminations.py#L322)은 Target 보호, Blocker 겹침 10 mm² 이하, 활성 물체 지지·기울기 및 상태 유효성, 실패 없음이 필요하다. `success_duration=0`이므로 첫 유효 스텝에 성립한다. 접촉이나 정지 속도를 요구하지 않는다. [종료 시 유효 성공 집계](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/events.py#L1691)와 [멀티뷰 기록](../src/contact_manipulation_symmetric/scripts/multiview_state.py#L145)에 계속 쓰인다.
- [특이점 종료 설정](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/events.py#L5657)에 초기 IK의 같은 특이점 임계치 검사도 연결되어 있다. 현재 이 필터는 꺼져 있다. 다른 IK 도달 가능성 및 충돌 검사는 별도로 남아 있다.

## 정리 가능한 계산과 보존 범위

| 계산 | 현재 사용처와 정리 시 주의점 |
|---|---|
| [terminal 지급액과 이력](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/events.py#L876) | 최초 성공 +10, 실패 0을 내부 계산하고 `success_paid`, `failure_paid`를 기록한다. PPO로 전달되지 않는다. 지급 이력만 분리하고 현재 성공 판정은 유지할 수 있다. |
| [clearance_progress_valid](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/events.py#L880) | 지지, Target 보호, 실패, 유효성을 합친 불리언을 저장하지만 두 진행 보상은 읽지 않는다. 별도 `support.progress_valid`는 미지지 상태의 확보 집계에 필요하다. |
| [특이점 여유도](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/events.py#L1775) | 종료와 비용이 꺼져도 별도 Jacobian 조회와 6×6 역행렬 계산이 남는다. OSC 자체 계산과 구분하고 멀티뷰 실패 사유 기록을 보존해야 한다. |
| [힘·토크 증가량](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/events.py#L839) | 두 비용이 비활성인데 이전 wrench와 증가량을 매번 갱신한다. F/T 센서 관측은 계속 필요하다. |
| [이전 지지 상실·기울기 조건](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/terminations.py#L167) | 30 mm·0.1초, 80°·0.2초 카운터는 진단용이다. 현재 종료는 [object_drop](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/terminations.py#L25)의 즉시 판정을 사용한다. 현재 [object_stability](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/rewards.py#L697)는 Blocker 기울기 5° 초과분만 사용한다. |
| [기타 설정과 버퍼](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/events.py#L93) | `stable_linear_velocity`, `stable_angular_velocity`는 성공 판정에서 읽지 않는다. `support_warning_distance`, `support_stability_decay`는 설정 검증에 남아 있다. 과거 `blocker_min_distance` 보상의 버퍼도 할당·초기화한다. |
| [과속 및 종료 시 부가 정보](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/events.py#L1782) | 과속은 내부 실패 판정과 종료 관리자에서 각각 계산한다. 로컬 RSL-RL PPO는 시간 제한 보정에 `time_outs`와 저장한 가치를 사용한다. 별도 `terminal_observation`, `terminal_env_ids`, `terminated`의 제거는 다른 소비자와의 호환 여부를 확인해야 한다. |

[CPU 단위 검사](../src/contact_manipulation_symmetric/tests/test_mdp.py) 중 관련 16개가 통과했다. 학습 코드, 실행 중인 프로세스와 설정은 변경하지 않았다.
