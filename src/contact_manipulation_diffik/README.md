# Contact Manipulation DiffIK

UR5e 팔은 F/T 센서 프레임 기준의 6축 상대 자세 명령을 받는다. 앞 3축은 위치 변위,
뒤 3축은 회전 벡터다. Isaac Lab의 damped least squares DiffIK가 관절 목표를 계산하고,
Joint Position 프로젝트와 같은 PD drive가 추종한다. Hand 제어와 배치·관측·보상·종료 조건은
`contact_manipulation_symmetric`의 공통 설정을 사용한다.

| 정책 명령 | 축별 속도 기준 | 50 Hz에서 축별 범위 |
|---|---:|---:|
| 센서 기준 위치 변위 (m) | 4 m/s | −0.080 ~ +0.080 m |
| 센서 기준 회전 벡터 (rad) | 180°/s | −0.06283 ~ +0.06283 rad |

정규화한 입력을 축마다 독립적으로 `[-1, 1]` 범위로 제한한다. 여러 축에 동시에 최대 입력을
줄 수 있으며, 세 이동 축이 모두 최대이면 명령 변위의 크기는 약 139 mm다. 각 축의 물리
범위는 속도 기준에 정책 스텝 시간 `env.step_dt`를 곱해 정한다. 이동에는 프로젝트에서
채택한 UR5e 공식 정격의 최대 TCP 속도를 축별 기준으로 사용하고, 회전에는 제조사가 표기한
개별 관절 최고 속도 180°/s를 적용한다. 기존 팔 과속 종료는 관측된 관절 속도에 적용된다.
[UR5e 공식 명세](https://www.universal-robots.com/media/1807465/ur5e_e-series_datasheets_web.pdf) ·
[프로젝트의 제조사 명세 근거](../../docs/UR5E_RELOCATION_REFERENCE_DISTANCE.md)

PPO와 모델 초기화는 OSC 및 Joint Position과 같은 공통 설정을 사용한다. 팔과 Hand의
Gaussian 초기 표준편차는 모든 채널에서 `1.0`이다.

저장소 루트에서 실행한다.

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation_diffik/scripts/train.py \
  --headless --num_envs 1024

./IsaacLab/isaaclab.sh -p src/contact_manipulation_diffik/scripts/play.py \
  --checkpoint logs/rsl_rl/contact_manipulation_diffik/<run>/model_0.pt --num_envs 1
```

Gym task는 `Isaac-Contact-Manipulation-DiffIK-UR5e-v0`이다. TensorBoard의
`Action/Applied`는 센서 기준 위치 변위 m와 회전 벡터 rad를 기록한다.
이전 DiffIK 체크포인트는 벡터 크기 제한이 적용된 명령을 사용하므로, 축별 제한 비교는
새로 학습을 시작한다.

다른 코드에서 Gym task를 불러올 때는 공통 패키지와 함께 설치한다.

```bash
./IsaacLab/isaaclab.sh -p -m pip install -e src/contact_manipulation_symmetric \
  -e src/contact_manipulation_diffik
```
