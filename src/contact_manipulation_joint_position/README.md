# Contact Manipulation Joint Position

UR5e 팔 6축을 관절 위치로 제어하고 Hand 6축은 기존 설정을 사용한다. 배치, 관측,
보상, 종료 조건과 학습 루프는 `contact_manipulation_symmetric`에서 가져온다.

팔은 저장소의 Sweeping Policy 예제와 같은 기본 `JointPositionAction`과 PD 게인을 사용한다.
명령은 `q_cmd = q_default + 0.5 × action`이다. `q_default`는 이 로봇 설정에 정의된 기본
관절 자세이며, 장면 reset은 기존 IK 스폰 자세를 사용한다. PPO는 공통 설정을 사용한다.

저장소 루트에서 실행한다.

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation_joint_position/scripts/train.py \
  --headless --num_envs 1024

./IsaacLab/isaaclab.sh -p src/contact_manipulation_joint_position/scripts/play.py \
  --checkpoint logs/rsl_rl/contact_manipulation_joint_position/<run>/model_0.pt --num_envs 1
```

Gym task ID는 `Isaac-Contact-Manipulation-JointPosition-UR5e-v0`이고, 로그는
`logs/rsl_rl/contact_manipulation_joint_position/`에 저장된다. 현재 명령 방식은 새 학습부터
적용된다. 초기 IK 자세를 명령 기준으로 사용한 이전 체크포인트는 당시 설정이 필요하다.

다른 코드에서 Gym task를 불러올 경우 아래 명령으로 두 패키지를 함께 설치한다.

```bash
./IsaacLab/isaaclab.sh -p -m pip install -e src/contact_manipulation_symmetric \
  -e src/contact_manipulation_joint_position
```
