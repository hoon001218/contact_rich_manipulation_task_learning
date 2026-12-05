# Contact Manipulation DiffIK

UR5e 팔은 F/T 센서 프레임 기준의 6축 상대 자세 명령을 받는다. 앞 3축은 위치 변위,
뒤 3축은 회전 벡터다. Isaac Lab의 damped least squares DiffIK가 관절 목표를 계산하고,
Joint Position 비교에서 사용한 UR5e PD drive가 추종한다. Hand 제어, 배치, 관측, 보상,
종료 조건, PPO, 학습·재생 진입점을 이 프로젝트에 포함한다. Isaac Lab과 로봇·선반·물체
에셋을 외부 의존성으로 사용한다.

`env_cfg.py`에서 Isaac Lab의 `DifferentialInverseKinematicsActionCfg`에 상대 자세 모드와
`scale=0.5`를 지정한다. 팔의 raw action에 scale을 곱한 결과는 앞 3축이 m, 뒤 3축이 rad이다.
raw action `1.0`은 해당 이동축에서 `0.5 m`, 회전축에서 `0.5 rad`를 명령한다. DiffIK는
센서 축에서 로봇 베이스 축으로 변환한 목표를 관절 각도로 변환한다. 관측 이력과 action-rate
보상은 팔의 raw action을 사용하며, 팔 과속 종료는 관측된 관절 속도를 검사한다.
[공식 Franka 상대 IK 예제](https://raw.githubusercontent.com/isaac-sim/IsaacLab/v2.3.2/source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/lift/config/franka/ik_rel_env_cfg.py)

PPO는 비교 실험에서 사용한 설정을 이 프로젝트의 `config/ur5e/agents/rsl_rl_ppo_cfg.py`에
둔다. 팔과 Hand의 Gaussian 초기 표준편차는 모든 채널에서 `1.0`이다. 보상 기본값은 이
프로젝트의 `shelf_manipulation_env_cfg.py`의 `RewardsCfg`에서 조정한다.

저장소 루트에서 실행한다.

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation_diffik/scripts/train.py \
  --headless --num_envs 1024 --max_iterations 90000 \
  env.rewards.clearance.weight=37.5 \
  env.rewards.blocker_relocation.weight=56.25

./IsaacLab/isaaclab.sh -p src/contact_manipulation_diffik/scripts/play.py \
  --checkpoint logs/rsl_rl/contact_manipulation_diffik/<run>/model_0.pt --num_envs 1
```

Gym task는 `Isaac-Contact-Manipulation-DiffIK-UR5e-v0`이다. TensorBoard의
`Action/Applied`는 센서 기준 위치 변위 m와 회전 벡터 rad를 기록한다.
직접 스케일 방식의 비교는 새로 학습을 시작한다. 이전 축별 클리핑으로 학습한 체크포인트는
당시 action 변환을 사용해야 한다. 같은 방식으로 학습을 재개할 때는 당시 reward weight를
명령에 지정한다.

다른 코드에서 Gym task를 불러올 때는 이 패키지를 설치한다.

```bash
./IsaacLab/isaaclab.sh -p -m pip install -e src/contact_manipulation_diffik
```

기본 순차 배치는 장면을 직접 생성한다. 카탈로그 기반 생성 모드를 선택할 때는 DiffIK
전용 캐시를 생성하거나 `env.initial_catalog_bundle_directory`에 별도 번들 경로를 지정할 수 있다.
