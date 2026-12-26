# Contact Manipulation Symmetric

## 실험 번호로 학습과 재생

`train.py`, `play.py`, `play_multiview.py`에서 같은 `--setup` 번호를 쓴다. 1번과 2번은 시간 비용의 효과를 비교한다. [구조와 센서 비교](../../docs/ablation_scene_plan_20261224/ABLATION_STUDY.md)는 2번을 기준으로 3~6번을 각각 처음부터 학습한다.

| `--setup` | 장면 처리 | 손목 F/T | Tactile | 시간 비용 가중치 |
|---|---|---|---|---|
| 1 | GNN + Attention | 사용 | 사용 | 학습 50% 완료 후 −0.3 |
| 2 | GNN + Attention | 사용 | 사용 | 처음부터 −0.05 |
| 3 | 전체 관측 MLP | 사용 | 사용 | 처음부터 −0.05 |
| 4 | GNN + Attention | 제외 | 사용 | 처음부터 −0.05 |
| 5 | GNN + Attention | 사용 | 제외 | 처음부터 −0.05 |
| 6 | GNN + Attention | 제외 | 제외 | 처음부터 −0.05 |

1번은 12월 25일 Base 8,700회 런을 바탕으로 손목 3축의 속도 상한을 6.28에서 3.14 rad/s로 낮췄다. 기본 90,000회 학습에서 시간 비용은 45,000회 완료 후 적용한다. 모든 번호에서 UR5e 6축 상한은 3.14 rad/s이고 추가 관성을 사용하며 팔 과속 종료를 끈다. 엄지 접촉과 Enclosure를 요구하는 진행 보상, 기록 갱신 방식, PPO와 배치 규칙은 공통이다. 시드를 생략하면 무작위로 시작한다.

**시간 비용 면제 기준**은 1~6번 모두 같다. Blocker의 XY 투영 OBB와 Access region의 겹침 면적이 양수에서 0으로 바뀐 시점에 Clearance·Relocation의 파지 조건을 적용한다. 이탈 직전과 이탈 순간에 각각 엄지 패드와 다른 손가락 패드가 하나 이상씩 Blocker에 접촉하고 Enclosure가 0.30 이상이어야 한다. 기본 접촉력 기준은 0.01 N 초과다. 두 시점 사이에 접촉 패드가 바뀌어도 된다. 그보다 앞선 접촉 이력과 진행 보상의 실제 지급 여부는 검사하지 않는다.

- 이탈한 순간부터 손을 놓아도 겹침이 0인 동안 면제를 유지한다. 이탈 후 처음 접촉하면 자격을 얻지 못한다.
- 겹침이 다시 양수가 되면 그 스텝부터 면제가 해제된다. 이후 파지 조건을 갖춰 다시 완전히 이탈하면 재획득할 수 있다. 에피소드 리셋 시 해당 환경의 파지 기록과 자격을 지운다.
- 면제에는 선반 지지, Target 보호, 내부 성공, 실패 여부를 요구하지 않는다. 종료와 성공 통계는 기존 판정을 사용한다. 실패 종료 스텝에는 Isaac Lab의 `is_alive`가 0이다. 타임아웃만 발생한 스텝에는 일반 면제 기준을 적용한다.

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/scripts/train.py --headless --num_envs 2048 --setup 1
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/scripts/play.py --setup 1 --num_envs 1 --checkpoint test_logs/base_computer/contact_manipulation_symmetric/2026-12-25_22-03-57/model_8700.pt
```

- **3번**은 물체와 빈 공간 154차원, 현재와 직전 로봇 관측 202차원을 연결하고 Actor와 Critic 각각 독립적인 `356 → 392 → 256 → 128 → 출력` MLP에 넣는다.
- **4~6번**은 두 시점 모두 Actor와 Critic에서 제외 센서의 값과 결측 표시를 차단한다. 직전 명령과 손끝 자세는 유지한다. 보상, 파지 판정, OSC와 센서 로그에는 실제 측정값을 계속 사용한다.
- **번호 저장과 복원**은 `params/env.yaml`의 `setup`, `params/agent.yaml`과 체크포인트 양쪽 모델의 `model_cfg.setup`을 통해 확인할 수 있다. 번호를 생략하면 재개와 재생 시 체크포인트의 번호를 복원한다. 다른 번호를 지정하면 환경을 생성하기 전에 중단한다. 1번 재생은 체크포인트 옆 `params/agent.yaml`의 학습 길이를 사용하며 파일이 없으면 현재 설정의 학습 길이를 사용한다.
- **이전 체크포인트**는 번호를 생략해 재생할 수 있다. Base 8,700회와 입력 구성이 같은 기존 전체 모델에는 1번 또는 2번을 명시할 수 있다. 3~6번에는 해당 조건으로 학습한 체크포인트가 필요하다.
- **번호를 생략한 새 학습**은 기존 코드 기본값을 유지한다. 현재 설정은 2번과 같고 번호는 저장하지 않는다. 학습에서 `--no-armature` 또는 `--space_attention`을 쓸 때도 번호를 생략한다.

## 로컬 USD로 학습과 재생

저장소 루트에서 기존 명령에 `--local_asset`을 추가하면 [USD/](../../USD/)에 저장한 장면 파일을 사용한다.
이 옵션은 `train.py`, `play.py`, `play_multiview.py`에 각각 지정한다. 체크포인트는 그대로 사용할 수 있다.

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/scripts/train.py --headless --num_envs 2048 --local_asset
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/scripts/play.py --num_envs 1 --local_asset
```

옵션을 생략하면 기존 Nucleus와 Isaac Lab의 기본 경로, 개별 USD 환경 변수 설정을 그대로 사용한다.
로컬 모드에서는 Hydra 설정을 읽은 후 장면 생성 전에 USD 경로를 덮어쓴다.
시작 로그의 `Using local scene assets from`과 학습 결과의 `params/env.yaml`에서 적용 경로를 확인할 수 있다.
스냅샷 파일이 빠지면 누락된 경로를 출력하고 중단한다. 손은 기존처럼 저장소의 URDF에서 생성한다.
보상·관측 모드와 물체 풀 설정은 로컬 USD 사용 여부와 독립적이다.

## UR5e armature 비교 학습

`train.py`, `play.py`, `play_multiview.py`는 기본으로 [UR5e 6축의 추가 관성](contact_manipulation_symmetric/armature.py)을 적용하고 `hand_velocity` 종료를 해제한다. 기존 `--armature` 명령도 그대로 동작한다. 동일한 시드로 두 조건을 비교하려면 아래 명령을 각각 실행한다.

```bash
# 기본 조건
python src/contact_manipulation_symmetric/scripts/train.py --headless --num_envs 2048 --seed 2886

# 추가 관성 0 및 과속 종료 활성화
python src/contact_manipulation_symmetric/scripts/train.py --headless --num_envs 2048 --seed 2886 --no-armature
```

| 설정 | 기본 또는 `--armature` | `--no-armature` |
|---|---|---|
| 팔 6축 armature (kg·m², shoulder pan부터 wrist 3 순서) | 1.73119, 1.53147, 1.86773, 0.21349, 0.20968, 0.21081 | 모두 0 |
| 팔 관절 속도 1 rad/s 초과 | 초과 비율만 기록 | 에피소드 종료 |
| UR5e 6축 `velocity_limit_sim` | 3.14 rad/s | 3.14 rad/s |
| 손가락 armature | 0.0001 | 0.0001 |

기본 보상 모드는 두 조건 모두 `thumb_record_early`다. 엄지 접촉 조건, 에피소드 기록 기준 진행 보상, 관절 속도 페널티, 다른 종료 조건과 PPO 설정은 동일하다. 시뮬레이터 관절 속도 제한도 유지한다. `--armature` 사용 시 시작 로그의 `[ARM]`에 실제 PhysX 값과 활성 종료 항목이 출력된다. TensorBoard에서 `JointVelocity/ArmOverLimitFraction`은 유효한 제어 스텝 중 팔 6축 하나 이상이 기준 속도를 넘은 비율이다.

체크포인트는 추가 관성 및 종료 조건을 자동 복원하지 않는다. **추가 관성 없이 과속 종료를 사용한 런은 재개·재생할 때 `--no-armature`를 붙인다.** 과거 손목 속도 제한 6.28 rad/s는 이 옵션으로 복원되지 않는다. 속도 모니터는 아래 두 미리보기 옵션 중 하나를 단독으로 사용한다.

## UR5e armature와 관절 속도 미리보기

저장소 루트에서 아래 두 명령 중 하나로 속도 모니터를 연다. 체크포인트를 생략하면 새로 초기화한 Actor의 Gaussian 분포에서 매 스텝 행동을 뽑는다. 초기 배치 분포를 유지하며 PPO 업데이트는 하지 않는다.

```bash
# UR5e 6축 추가 관성 0
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/scripts/play.py --local_asset --zero_armature_preview --seed 42

# UR5e 6축에 실험용 추가 관성 적용
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/scripts/play.py --local_asset --armature_preview --seed 42
```

저장된 정책은 같은 명령에 `--checkpoint 경로/model_17600.pt`를 추가한다. 이 경우 기존 play와 같이 평균 행동을 사용하고 저장된 iteration의 배치 단계를 적용한다. 기본 armature로 학습한 정책은 변경한 물리 조건에서 다르게 움직일 수 있다.

- 두 미리보기 모두 `hand_velocity` 종료만 해제한다. 시간 만료, 물체 낙하·기울기, 선반 및 Target 변위 종료와 손가락 관성은 유지한다. 관성 관련 옵션을 모두 생략하면 기본 물리 설정을 사용한다.
- `--zero_armature_preview`는 팔 6축의 추가 관성을 0으로 지정하고 [Armature OFF](../../docs/armature_20261224/velocity_monitor_zero.png)를 표시한다. `--armature_preview`는 [실험용 관성](../../docs/armature_20261224/README.md)을 적용하고 [Armature ON](../../docs/armature_20261224/velocity_monitor.png)을 표시한다.
- 왼쪽 패널은 제어 주기마다 초기 선택 환경의 실제 각속도를 rad/s로 표시한다. 그래프는 최근 2초, 노란 선은 ±1 rad/s, 오른쪽 열은 현재 에피소드의 관절별 절대 최고 속도다. 기준 초과 수치는 빨간색이다. 아래의 초과 스텝 수는 재생 시작부터 누적한다.
- `Pause`로 정지하고 `Step`으로 한 제어 스텝씩 진행한다. `Resume`으로 다시 재생한다. `Speed`는 1배, 0.5배, 0.25배 순으로 바뀌며 물리 시간 간격은 유지한다.

## 로컬과 서버의 실험 설정 전환

[로컬 기본 설정](contact_manipulation_symmetric/shelf_manipulation_env_cfg.py#L24)인 `WRAP_MODE = "thumb_record_early"`는 Base의 기록 갱신 보상에 첫 제어 스텝부터 시간 비용을 적용한다. 12월 25일 Base의 지연 적용 조건은 `--setup 1`로 선택한다. 아래의 다른 과거 실험을 코드에서 선택할 때는 `--setup`을 생략한다.

| 모드 | Clearance 30 · Relocation 42 접촉 조건 | 최소 Enclosure | Actor·Critic 각각의 입력 | Enclosure 가중치 | 이동 비용 가중치 | 시간 비용 시작 및 가중치 |
|---|---|---|---|---|---|---|
| **로컬 기본** `thumb_record_early` | 엄지 + 검지~소지 중 하나 이상 | 0.30 | 2시점 356D | 3 | −1 | 처음부터 −0.05 |
| Base 기록 갱신 `thumb_record` | 엄지 + 검지~소지 중 하나 이상 | 0.30 | 2시점 356D | 3 | −1 | 학습 50%부터 −0.3 |
| 재진입 감점 `thumb_reentry` | 엄지 + 검지~소지 중 하나 이상 | 0.30 | 2시점 356D | 3 | −1 | 학습 50%부터 −0.3 |
| 시간 비용 조기 적용 `thumb_early` | 엄지 + 검지~소지 중 하나 이상 | 0.30 | 2시점 356D | 3 | −1 | 처음부터 −0.05 |
| Base B안 `thumb` | 엄지 + 검지~소지 중 하나 이상 | 0.30 | 2시점 356D | 3 | −1 | 학습 50%부터 −0.3 |
| 기존 서버 `1` | 패드 3개 이상 | 0.30 | 2시점 356D | 3 | −1 | 학습 50%부터 −0.3 |
| C안 `thumb_or_palm` | (엄지 또는 손바닥) + 검지~소지 중 하나 이상 | 0.30 | 2시점 356D | 3 | −1 | 학습 50%부터 −0.3 |
| 이전 로컬 `0` | 현재 접촉 | 없음 | 1시점 255D | 0 | 0 | 학습 50%부터 −0.3 |

`thumb_record`와 `thumb_record_early`에서는 `params/env.yaml`의 `mdp.wrap_progress_records`가 `true`다. [진행 기록](contact_manipulation_symmetric/mdp/rewards.py#L435)은 각 환경의 리셋 시점부터 시작한다.

- Clearance는 최초 겹침 대비 개선율의 최고값을 0에서 시작하고, 그 값을 넘은 부분만 인정한다. 60% → 30% → 60% → 80%라면 마지막 이동에서 20%p만 새로 인정한다.
- Relocation은 초기 빈 영역과 전면 통로 전체에 대해 Blocker 중심에서 가장 가까운 거리 하나를 기록한다. 단축한 거리만 `4 m/s × step_dt`로 나누고 최대 1로 제한한다. 한 구역에 도달해 거리가 0이 되면 다른 구역으로 옮겨도 이 항의 추가 보상은 없다.
- 유효한 관측마다 기록을 갱신한다. 두 시점 모두 파지 조건을 만족한 구간에만 현재 접촉 패드 수를 곱해 지급한다. 재파지와 rollout 전환 시에는 기록을 유지한다. 배치가 리셋된 환경의 기록만 초기화한다.

표의 이동 비용은 감싸기 전 이동에 대한 `blocker_unwrapped_motion`이다. `thumb_reentry`에만 [중심 재진입 비용](../../docs/reentry_20261224/README.md) `rewards.blocker_reentry.weight=-7.5`가 적용된다. 중심이 Access region 경계에 도달한 뒤 안쪽 깊이가 증가한 스텝에 접촉 수와 무관하게 재진입 깊이 증가량과 Clearance 감소량으로 감점한다. 다시 밀어낼 때는 Base와 같은 진행 보상을 받는다.

로컬 기본값은 `time_penalty_start_fraction=0.0`이다. 50 Hz에서 [면제 기준](#실험-번호로-학습과-재생)을 충족하지 않은 생존 스텝당 첫 스텝부터 −0.001점이다. `thumb_record`는 90,000회 중 45,000회 완료 후부터 스텝당 −0.006점이다. 실제 적용값은 TensorBoard의 `Curriculum/time_penalty`에서 확인한다. 기존 [시간 비용 조기 적용 실험](../../docs/training_comparison_20261223/time_penalty.md)의 `thumb_early`는 매 스텝 개선량을 사용한다.

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/scripts/train.py --headless --num_envs 2048
```

12월 23일 로컬 3패드 런 또는 12월 21일 서버 설정 `45063fe`는 `WRAP_MODE = "1"`로 재현한다. 기존 Base B안은 `"thumb"`, hg의 C안은 `"thumb_or_palm"`을 선택한다. 시드를 생략하면 무작위로 선택한다.

이전 로컬 기록 `2026-12-21_21-08-56`과 같은 관측, 보상, 환경 수와 시드로 학습하려면 `WRAP_MODE = "0"`으로 설정한 뒤 다음 명령을 사용한다.

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/scripts/train.py --headless --num_envs 2048 --seed 1439 --no-armature
```

## 리셋 인덱스 오류 진단

독립 배치에서 `robot_start_cuda_graph=False`이고 진단이 활성화되면 `reset_scene`에서도 단계별로 동기화한다. 배치 생성, 초기 자세 후보 생성, IK·FK 계산, 충돌 검사, 인덱스 계산, 후보 선택을 구분한다. 선택 전에 각 인덱스가 자기 환경의 후보 구간에 있는지 확인한다. 실패 시 런 폴더의 `robot_start_failure.json`에 마지막으로 동기화를 통과한 단계(`last_completed`), 실패 구간(`phase`), 확보한 환경 ID·시드와 후보 인덱스를 저장한다. `entry`에서 실패하면 해당 배치 생성 전부터 오류가 존재했을 수 있다. 단계별 동기화는 속도와 오류 재현에 영향을 줄 수 있다.

학습 명령에 `env.reset_index_trace_from_step=5800`을 붙이면 이번 프로세스의 제어 스텝 5,800부터 [리셋 진단](contact_manipulation_symmetric/mdp/reset_diagnostics.py)을 켠다. 기본값 −1이면 끈다. 체크포인트에서 재개할 때 즉시 진단하려면 0을 지정한다. 아래 예시는 `WRAP_MODE = "0"`인 런이다. 학습 iteration과 별도로 세는 값이다.

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/scripts/train.py \
  --headless --num_envs 2048 --seed 9605 \
  --resume --load_run 2026-12-21_23-45-44 --checkpoint model_150.pt \
  env.reset_index_trace_from_step=0
```

활성화하면 `reset_task`의 텐서 인덱싱 전후에 CUDA를 동기화하므로 학습이 느려질 수 있다. 독립 배치 생성 시점과 리셋 진입 시점의 환경 ID를 비교하고, 같은 ID 텐서를 다시 사용할 때 값이 바뀌었는지 확인한다. 오류가 발생하면 새 런의 `reset_index_failure.json`에 시드, 환경 ID, 실패 단계, 텐서 크기와 traceback을 남기고 원래 예외를 전달한다. `entry` 또는 `before_index`에서 동기화가 실패했다면 해당 인덱싱은 실행 전이다. 다른 이벤트나 PhysX 단계에서 먼저 중단되면 파일이 없을 수 있다. 재개는 새 배치를 생성하므로 직전 물리 상태까지 재현하지는 않는다.

## 현재 로봇 상태와 직전 행동 (2026-12-21)

기본 설정과 기존 서버 및 B·C안은 [`robot_history_steps=2`, `observe_fingertip_poses=True`](contact_manipulation_symmetric/shelf_manipulation_env_cfg.py)를 사용한다.
Actor와 Critic 모두 장면 154D와 현재·직전 로봇 관측 101D씩을 합쳐 356D를 받는다. 아래 표는 한 시점의 로봇 관측을 나타낸다.

| 로봇 관측 내 인덱스 | 내용 | 차원 |
|---|---|---:|
| `0:24` | 팔과 손의 현재 관절 위치·속도 | 24 |
| `24:31` | 현재 EEF 자세 | 7 |
| `31:37` | 현재 F/T 측정값 | 6 |
| `37:54` | 현재 촉각 패드 접촉 상태 | 17 |
| `54:66` | 직전 제어 구간에서 적용한 팔 wrench와 손 명령 | 12 |
| `66:101` | 현재 손끝 자세 5개, 엄지·검지·중지·약지·소지 순 | 35 |

- 각 손끝은 로봇 Base 기준 `(x, y, z, qx, qy, qz, qw)`다. 위치는 접촉 보상과 같은 손끝 패드 표면 대표점(m), 회전은 해당 패드 링크의 방향이다. `qw`가 음수면 부호를 뒤집는다. 기존 EEF와 OBB의 쿼터니언은 WXYZ를 유지한다.
- 손끝은 `env.scene_frame=eef`여도 Base 기준이다. 정책 주기 20 ms마다 새 측정값을 넣는다. 리셋한 환경은 초기 자세를 관측하고 직전 명령은 0으로 둔다.
- 이전 로컬 255D 실험을 재개하려면 `WRAP_MODE = "0"`으로 설정한다. 손끝을 추가하기 전의 두 스텝 모델은 `env.robot_history_steps=2 env.observe_fingertip_poses=False`를 사용한다. 다른 설정도 저장 당시와 맞춘다. 관측 크기를 바꿀 때는 새 학습을 시작한다. 두 재생 스크립트는 저장된 관측 크기를 자동으로 복원한다.

## 장면 좌표계 실험 A (2026-12-21)

새 학습의 기본값은 [`scene_frame="base"`](contact_manipulation_symmetric/shelf_manipulation_env_cfg.py)다.
Actor와 Critic 모두 관측한 물체 OBB와 초기 빈 공간을 로봇 Base 좌표계로 받는다.
기본 비전 설정에서는 손목을 움직여도 같은 에피소드의 장면 154D가 유지되고 로봇 관측 101D는 계속 갱신된다.
F/T 측정과 OSC 명령은 센서 좌표계를 유지한다.

저장소 루트에서 새 학습을 시작한다. 환경 수는 서버 사양에 맞춰 지정할 수 있다.

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/scripts/train.py --headless --num_envs 2048
```

기존 손목 기준으로 비교하려면 명령 끝에 `env.scene_frame=eef`를 붙인다.
재개할 때는 저장된 좌표계와 일치해야 한다. `play.py`와 `play_multiview.py`는 체크포인트에서
좌표계를 복원하며, 좌표계 정보가 없는 이전 체크포인트는 `eef`로 처리한다.

## Blocker 접촉 보상 (2026-12-21)

[기본 설정](contact_manipulation_symmetric/shelf_manipulation_env_cfg.py#L243)은
`blocker_pad_weights=None`, `weight_progress_by_pad=False`로 손바닥과 손가락의 17개 패드를 균등하게 평가한다.
Contact hold(3)는 Blocker에 새로 닿은 패드당 0.5점, 직전 제어 시점에도 닿은 패드당 1점을 준다.
이전 로컬 설정은 Clearance(30)와 Relocation(42)의 양의 개선량에 현재 접촉한 패드 수를 곱한다. 손끝 한 개로도 진행 보상을 받을 수 있다.
감싸기 조건을 사용하는 모드는 직전과 현재 제어 시점 모두에서 가중치 적용 전 Enclosure가 0.30 이상이고 다음 접촉 조건을 만족한 구간에만 같은 계산을 적용한다.

- 기존 서버 `1`은 Blocker에 직접 닿은 패드가 3개 이상이어야 한다.
- `thumb`, `thumb_record`, `thumb_record_early`, `thumb_reentry`, `thumb_early`는 엄지 패드 4개 중 하나 이상과 검지~소지 패드 12개 중 하나 이상이 같은 시점에 Blocker에 직접 닿아야 한다. 엄지와 검지 두 패드만으로도 통과한다. 손바닥은 어느 손가락도 대신할 수 없지만 통과 후 보상 배율에는 포함된다.
- C안 `thumb_or_palm`은 B안의 엄지 접촉을 손바닥 접촉으로 대체할 수 있다. 직전 시점에 엄지와 검지, 현재 시점에 손바닥과 중지가 닿아도 통과한다. 손바닥과 엄지만 닿거나 검지~소지만 닿으면 통과하지 못한다.

두 시점의 패드 조합은 달라도 된다. 한 시점이라도 조건을 놓치면 해당 구간의 진행 보상은 0이다. 다시 조건을 만족하면 그 시점부터 다음 시점까지의 개선량을 평가한다.
[공통 기준](contact_manipulation_symmetric/mdp/events.py#L112) 중 `env.mdp.wrap_min_enclosure=0.30`은 감싸기 조건을 사용하는 모든 모드에 적용한다. `env.mdp.wrap_min_contacts=3`은 기존 서버의 진행 보상과 이들 모드의 이동 비용에 적용한다.
접촉력의 기준은 `env.mdp.tactile_threshold`이며 기본값 0.01 N을 초과해야 한다.
환경 초기화 시 설정을 읽으므로 이미 실행 중인 학습에는 변경이 반영되지 않는다.

### 감싸기 전과 접촉이 풀린 뒤의 이동 비용

기존 서버와 B·C안에서 [`blocker_unwrapped_motion`](contact_manipulation_symmetric/mdp/rewards.py#L398) 비용을 면제하고 기준점을 옮기는 조건은 동일하다. 직전과 현재 시점 모두 3개 이상 패드가 Blocker에 접촉하고 Enclosure가 0.30 이상이어야 한다. 따라서 C안에서 손바닥과 검지 두 패드만으로 진행 보상을 받으면서도 이동 비용이 발생할 수 있다. 반대로 검지·중지·약지만 접촉하면 이동 비용만 면제될 수 있다.
조건 미충족 구간에서는 Blocker 중심의 XY 최대 변위가 10 mm를 넘으면 초과량의 제곱에 비례해 감점한다.
기준점은 리셋 위치에서 시작하고, 조건을 충족한 구간마다 그 끝 위치로 옮긴다. 최대 변위가 30 mm면 누적 0.0075점, 이후 50 mm까지 밀리면 추가 0.0225점을 감점한다.
정지하거나 기존 최대 변위 안에서 움직이면 추가 비용이 없다. 재파지해도 이미 사용한 한도는 유지한다. 에피소드 전체 감점은 기본 가중치에서 최대 0.09점이다.

진행 보상의 조건을 유지하고 [이동 비용](../../docs/enclosure_20261221/wrap_motion_cost.md)만 끄려면 학습 명령 끝에 `env.rewards.blocker_unwrapped_motion.weight=0.0`을 붙인다.

## Blocker 감싸기 보상 (2026-12-21)

[`blocker_enclosure`](contact_manipulation_symmetric/shelf_manipulation_env_cfg.py#L134)의 가중치는 이전 로컬 `0`에서 0이고 나머지 모드에서 3.0이다.
손끝을 포함한 17개 패드의 현재 표면 기준점으로 볼록껍질을 만들고, 그 부피 중 현재 Blocker OBB가 차지하는 비율을 매 제어 스텝에 보상한다.
큰 상자의 중심이 손 밖에 있어도 들어온 부분만큼 점수를 받는다. 접촉 신호는 요구하지 않으며 손이 물체에서 완전히 떨어져 두 부피가 겹치지 않으면 0점이다.
손 부피가 작아져도 비율이 오를 수 있으므로 실제 안쪽 패드 접촉과 주변 물체 변위를 함께 평가한다.

학습 명령 끝에 `env.rewards.blocker_enclosure.weight=0.0`을 추가하면 독립적인 감싸기 보상만 꺼진다.
서버 실험은 감싸기 조건 판정에 필요한 점유율을 제어 스텝마다 한 번 계산해 공유한다. 이전 로컬 설정에서는 이 계산을 건너뛴다.
[점유율 검증](../../docs/enclosure_20261221/README.md)

## 물체와 초기 빈 공간을 함께 관측하는 A안

학습에서는 [ShelfManipulationEnvCfg.max_spaces](contact_manipulation_symmetric/shelf_manipulation_env_cfg.py) 한 곳으로 Actor와 Critic의 입력 구성을 함께 선택한다. 두 모델의 관측은 같고 가중치는 독립적이다.

| 학습 설정 | 그래프 | 관측 차원 | 장면 출력 |
|---|---|---:|---:|
| `env.max_spaces=6` (기본) | 물체 10슬롯 + 초기 공간 최대 6개 | 255 | 128 |
| `env.max_spaces=0` | 기존 물체 10슬롯 | 201 | 128 |
| `--space_attention` | 물체 10슬롯 + 초기 공간 최대 6개, 공간 전용 query 추가 | 255 | 192 |

저장소 루트에서 첫 번째 명령으로 A안을 학습한다. 두 번째 명령으로 공간 검출과 공간 관련 연산을 끄고 기존 물체 전용 GNN을 학습한다. 다른 학습 설정은 같다.

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/scripts/train.py --headless --num_envs 1024
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/scripts/train.py --headless --num_envs 1024 env.max_spaces=0
```

구조를 바꾸면 새 학습을 시작한다. 이어 학습할 때는 체크포인트와 같은 설정을 쓴다. `play.py`와 `play_multiview.py`는 체크포인트의 설정을 자동으로 읽으며, `max_spaces`가 없는 이전 모델은 0으로 복원한다.

- 초기 정면 깊이 영상과 카메라·선반 보정값으로 확인한 빈 칸을 겹치지 않는 직사각형으로 분할한다. 짧은 변이 가장 긴 사각형을 먼저 떼고, 동률이면 넓은 쪽을 고른다.
- 관측된 Blocker의 바닥 면적 이상인 조각 중 넓은 순으로 6개까지 사용한다. 면적이 같으면 Blocker 중심과 사각형 사이의 거리가 짧은 쪽을 우선한다. 생성기의 예약 영역과 보상용 영역은 입력하지 않는다.
- 공간마다 중심과 가로·깊이 방향의 반쪽 변 벡터를 물체와 같은 좌표계의 3D 값 3개로 표현한다. 비어 있는 슬롯은 메시지와 attention에서 제외한다.
- `env.initial_vision.space_backend=auto`가 기본이다. CUDA 학습에서는 초기 깊이 영상의 빈 공간 검출부터 직사각형 분할과 노드 선정까지 GPU로 처리한다. 이전 CPU 계산은 `env.initial_vision.space_backend=cpu`로 선택한다. [정확도 및 처리 시간 비교](../../docs/independent_resets_20261215/gpu_space/README.md)
- [통합 GNN](contact_manipulation_symmetric/config/ur5e/agents/space_graph.py)은 두 층 모두에서 물체 간, 물체와 공간 간, 공간 간 메시지를 교환한다. Target과 Blocker에서 만든 두 query가 전체 유효 노드를 읽는다. 128D 장면 출력에 로봇 관측 101D를 합친 MLP 입력은 229D다.

### 빈 공간 전용 Attention 실험

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/scripts/train.py --headless --num_envs 1024 --max_iterations 90000 --space_attention
```

Actor와 Critic은 각각 기존 128D 출력에 64D를 추가한다. 두 층의 메시지 교환을 마친 Target과 Blocker의 특징을 연결해 세 번째 query를 만든다. 별도로 학습하는 key와 value에는 같은 GNN의 유효 공간 노드만 사용한다. 물체가 많아도 이 경로에서는 공간끼리만 가중치를 나눈다. 공간이 하나면 그 공간의 value를 그대로 전달하고, 하나도 없으면 64D가 모두 0이다. 장면 192D와 로봇 관측 101D를 합친 MLP 입력은 293D다.

이 실험은 `env.max_spaces=6`을 사용한다. 재개할 때도 `--space_attention`을 붙인다. 기본 128D 모델을 새로 학습하려면 옵션을 생략한다. 재생 시에는 별도 옵션이 필요 없다.

## 이전 실험 기록

**2026-11-17 Attention-only 비교:** 새 학습의 Actor·Critic은 각각 독립 GNN·역할별
attention의 출력128D를 장면 표현으로 사용한다. Target·Blocker는 query 생성에 계속
사용하며, 기존 직접 특징·전체 평균을 붙이는320D 경로도 보존한다. 현재·직전 이력132D를
합친 MLP 입력은452D에서260D가 되고, 은닉층256→128·ELU와 PPO 설정은 유지한다.

`config/ur5e/agents/rsl_rl_ppo_cfg.py`의 `ContactActorCfg.model_cfg`에서
`ModelCfg(scene_readout="attention")`을 사용한다. 바로 아래 주석으로 남긴
`ModelCfg(scene_readout="full")` 줄로 바꾸면 Actor·Critic 모두 기존 구조로 돌아간다.
파일 수정 없이 기존 학습 명령 뒤에 다음을 붙여320D를 선택할 수도 있다.

```bash
agent.actor.model_cfg.scene_readout=full agent.critic.model_cfg.scene_readout=full
```

128D 실험은 새 학습으로 시작하고 기존 비전 갱신 실험의 실행 명령에
`--run_name attention128`을 추가해 구분한다. 비전 갱신 주기는 이 변경에서 수정하지
않았으므로 대조군과 같은 값을 명시한다.320D↔128D 사이의 checkpoint 재개는 거부하고,
play는 저장된 readout을 자동 복원한다. 이전 checkpoint에서 해당 필드가 없으면320D로
해석한다. 진행 중인 학습은 그대로이며, 실행·테스트는 하지 않았다.
이 runner를 상속하는 기존 파생 task도 새 기본값을 사용하므로,320D 비교를 유지할 때는
위의full 설정을 지정한다.

**2026-11-17 물체 종료 조건 통합:** 활성 물체 중 하나라도 link 원점의 world 높이가
`1.04m` 미만이거나 upright 기준 `|roll|` 또는 `|pitch|`가 `0.9rad`(약51.6°)를 넘으면
`object_drop`으로 즉시 종료한다. 기존 `object_support_lost`·`object_tilt` 종료 term을
대체하며, YCB 원본 frame의 −90° 회전은 upright 보정 후 평가한다. 관측10slot 외의
활성 물체도 검사하고 미사용 pool은 제외한다. 기준값은 `MdpCfg.object_drop_height`와
`MdpCfg.object_drop_rotation`이다. 기존 성공의 지지·잔류 검사와 Object stability 비용은
유지한다. 사용자가 주석 처리한 `success` 종료는 그대로이며 실행 검증은 하지 않았다.

**2026-11-17 Clearance·Relocation은 양의 개선량만 지급:** 양·음 분리 대신
각각의 `max(진행량,0)` 항만 사용한다. 현재 Blocker 접촉 pad 수를 곱하며 weight는 각각30이다.

| TensorBoard 항목 | Weight 적용 전 값 | Weight |
|---|---|---:|
| `Episode_Reward/clearance` | `n_t * max(C_t-C_prev, 0)` | +30 |
| `Episode_Reward/blocker_relocation` | `n_t * max(s,0)` | +30 |

`C=1-O/O0`, `s=clip((d_prev-d)/(4.0*step_dt),-1,1)`이다.
악화·정체·무접촉에서는 두 항이0이다. `clearance_regression`과
`blocker_relocation_regression`은 기본·파생 cfg에서 제거했다.
Relocation의 목표는 기존 목적지·전방 통로의 합집합이며 기준 거리는50Hz에서80mm다.
Manager의 dt1회 적용·snapshot·부분 reset은 유지한다. 이전 signed/regression 함수는
보존하지만 활성 설정에서는 호출하지 않는다. 학습2·3의 과거 exponential 양수 함수도 유지한다.
과거 signed 로그와 현재 양수 전용 로그는 의미가 다르다. 학습 중이므로 실행·테스트하지 않았다.

## 물체 배치와 커리큘럼

기본 학습과 `play.py`에서는 환경별로 새 에피소드가 시작될 때 그 자리에서 배치를 생성한다.
진행 중인 환경의 물체, 초기 관측, 접촉 이력과 시간제한은 그대로 유지한다.
CPU 작업자는 기본 최대 8개이며, 사용 가능한 논리 CPU 수의 절반을 넘지 않는다.
32환경 미만이거나 `env.layout_workers=0`이면 배치를 직렬로 생성한다.
비전은 한 묶음에 최대 64개 환경을 처리한다. [이전 설정](../../docs/independent_resets_20261215/gpu_space/scaling/README.md)으로 실행하려면
`env.layout_workers=4 env.initial_vision.ray_batch_size=32`를 붙인다.
기존 공통 장면과 재시도 방식을 사용하려면 `env.independent_scene_resets=false`를 붙인다.
`play_multiview.py`는 기존 장면 단위 평가를 위해 공통 장면 모드를 사용한다.
[측정 결과와 재실행 방법](../../docs/independent_resets_20261215/README.md)을 참고한다.

`shelf_manipulation_env_cfg.py`의 `scene_layout_mode`로 학습과 재생에 쓸 배치를 고른다.
기본값은 `"main"`이다. 기존 배치로 돌아갈 때는 `"rollback"`으로 바꾸거나
학습, 재개, `play.py`, `play_multiview.py` 명령 끝에 `env.scene_layout_mode=rollback`을 붙인다.
두 모드 모두 기본 배치 상한은 Target과 Blocker를 포함해 15개다.
환경마다 학습 물체 10종을 4개씩 총 40개 준비하며 정책의 물체 관측은 최대 10개로 유지한다.
Target과 같은 종류는 중복 배치하지 않으므로 14개 이상 놓을 때는 최소 5종이 필요하다.
YCB 네 종류의 접촉 오프셋은 5 mm다. 나머지 물체의 접촉 오프셋과 모든 물체의 rest offset은 USD를 따른다.
[object_pool.py](contact_manipulation_symmetric/config/object_pool.py#L7)에서 `MAX_ACTIVE_OBJECTS = 15`, `OBJECT_COPIES_PER_ASSET = 4`, `YCB_CONTACT_OFFSET_M = 0.005`로 설정한다. 단위는 m다.
기존 50개 풀은 `OBJECT_COPIES_PER_ASSET = 5`, YCB 원본 오프셋은 `YCB_CONTACT_OFFSET_M = None`으로 선택한다.
학습, 재개, 재생 시 같은 값을 사용한다. [설정별 측정 결과](../../docs/independent_resets_20261215/contacts/README.md)

기존 15–25개 배치와 80개 물체 풀을 재현하려면 당시의 배치 모드를 선택하고
`MAX_ACTIVE_OBJECTS = 25`와 `OBJECT_COPIES_PER_ASSET = 8`을 함께 설정한다. 대기 물체를 키네마틱으로
전환했던 실험이라면 명령 끝에 `env.independent_scene_resets=false env.dynamic_parking=false`도 붙인다.

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/scripts/train.py --num_envs 1024 --headless
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/scripts/train.py --num_envs 1024 --headless env.scene_layout_mode=rollback
```

### 대기 물체의 중력 상쇄

학습과 재생에서 `env.dynamic_parking=true`가 기본값이다. 모든 물체는 Dynamic 상태를 유지한다.
선반에 놓지 않은 물체만 기존 공중 대기 위치에서 질량중심에 중력과 크기가 같고 방향이 반대인 힘을 받는다.
선반에 놓인 물체의 상쇄력은 0이다. 부분 리셋에서는 해당 환경의 상쇄력만 복원한다.
기존 Kinematic 방식은 모든 환경의 활성 물체가 같은 공통 장면 모드에서만 지원한다.

로봇 접촉 없이 각 배치의 첫 200 ms를 비교하려면 아래 명령을 실행한다.
두 결과는 별도 디렉터리에 저장되며 `parking_error`는 대기 물체의 최대 위치 오차(m)다.

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/tests/probe_shelf_scan.py --headless --num_envs 1024 --seed 42 --start 0 --end 30
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/tests/probe_shelf_scan.py --headless --num_envs 1024 --seed 42 --start 0 --end 30 --kinematic-parking
```

### 물체 수 증가 일정

| 완료한 iteration | `main`의 배치 | 쉬움 / 중간 / 어려움 |
|---|---|---|
| 0~5,000 | 주변 물체 5~7개, Target·Blocker 포함 총 7~9개 | 각 1/3 |
| 10,000 | 총 11~12개 요청 | 각 1/3 |
| 15,000 이상 | 총 15개 요청 | 각 1/3 |

경로는 Blocker에 가까운 경계와 반대쪽 경계에서 각각 측면 직행, 앞쪽 우회, 통과 불가로 구분한다.
가까운 쪽으로 직행할 수 있으면 쉬움, 가까운 쪽 우회 또는 반대쪽 직행이 최선이면 중간,
반대쪽 우회만 가능하면 어려움이다. 새 배치마다 난이도를 독립 추첨한다.
Access 폭은 Target 정면 폭과 202 mm 중 큰 값에 좌우 10 mm씩 더한다.
Relocation에는 생성기가 비워 둔 목적지와 그 앞쪽 통로를 사용한다.

`train.py`는 환경 생성 전에 `CurriculumCfg.scene_layout`에 Isaac Lab의 `CurriculumTermCfg`를 등록한다.
초기 주변 물체 수는 장면마다 5·6·7개 중 하나를 같은 확률로 추첨한다.
경로를 제한하는 물체도 여기에 포함한다. 경로에 필요한 수가 추첨값을 넘으면 필요한 물체를 모두 유지한다.
5,000~15,000 구간에서는 장면별 초기 수에서 최종 수까지 선형 보간하고 소수점 이하는 버린다.
난이도별 추첨 확률은 전 구간 동일하다.
부분 리셋 때 선택된 환경에만 현재 커리큘럼을 적용한다.
재개 시 저장된 `iter + 1`부터 진행하며 재생은 해당 시점의 확률과 밀도를 유지한다.
TensorBoard에서 `Curriculum/scene_layout`은 목표 분포와 진행률,
`Reset/layout_difficulty`와 `Reset/scene_object_count`는 리셋한 환경들의 난이도(0·1·2)와 실제 물체 수의 평균이다.
공간이 부족하면 실제 개수는 요청한 수보다 적을 수 있다.

이전 `main`의 두 물체 시작과 난이도 일정을 재현하려면 다음 세 옵션을 함께 지정한다.

```bash
env.layout_initial_neighbor_range=null env.layout_two_object_warmup_iterations=5000 'env.layout_curriculum_start_weights=[0.85,0.10,0.05]'
```

`rollback`에서는 기존 생성기와 `scene_object_count` 커리큘럼을 사용한다.
완료한 iteration 10,000까지 두 물체만 두고 45,000까지 총 15개로 늘린다.
재생은 체크포인트 시점과 무관하게 전체 배치로 한다.
`env.scene_layout_mode=rollback env.scene_object_curriculum_start_iteration=null`을 함께 지정하면
학습 첫 장면부터 기존 전체 배치를 적용한다.

**접촉 마찰**은 새 배치를 만드는 환경의 활성 물체마다 독립적으로 추첨한다.
물체–선반 사이의 정적 마찰계수는 `[0.25, 0.4]` 범위에서 뽑고 동적 마찰계수는 그 값의 0.8배로 둔다.
한 물체의 모든 hull은 같은 값을 사용한다. 공통 장면 모드에서는 같은 배치에서 재시도할 때 값을 유지한다.
Hand 전체–물체 접촉은 정적 0.8, 동적 0.64다.
고정 선반0.4/0.32 `min`·물체 `average`·Hand `max`로 실제 접촉 쌍의 값을 맞춘다.
물체–물체는 양쪽 계수의 평균이다.128개 bucket과 공식 PhysX material API를 사용하며
매 step 재질을 갱신하지 않는다. 공식 기본 event는 물체 collection을 지원하지 않아
collection의 native reshape/get/set API로 연결한다.80%는 실측 상수가 아닌 근사 가정이며
기본 재질은 `env_i/ContactMaterials`의 **환경당3개 정의**를 공유하며 geometry
prototype에 물리 재질을 복사하지 않는다.1,024환경에서3,072개이고 pool 크기와 무관하다.
앞선 월드 전체3개 공유는 PhysX 병렬 복제에서 native abort를 재현해 대체했다.
근거는 TRAINING_LOG164절, 물체별 샘플링은165절, 최종 공유 재질 수정은168절을 따른다.

**초기 높이 여유**는 선반 윗면과 물체를 세운 자세의 하단 사이에 두는 간격이다.
`main`은 1 mm(`env.layout_spawn_height_offset=0.001`), `rollback`은 0.1 mm(`spawn_rules.spawn_height_offset=0.0001`)를 사용한다.
Mustard Bottle은 [기존 32개 볼록체의 하단](../../docs/independent_resets_20261215/mustard/README.md)이
USD 메시보다 1.7080402 mm 낮아 그만큼 높여 놓는다. 나머지 물체는 기존 메시 하단을 사용한다.
생성·vision/IK 입력·reset이 같은 높이를 사용한다.

**2026-11-17 pad 방향 보상:** `blocker_normal_alignment`는 현재 Blocker 중심을 향하는
**손끝 cap5개를 제외한12개 pad**의 `mean(exp(-a*(1-cosine)))`을 지급한다.
제외 대상은 엄지4번과 검지·중지·약지·소지의3번 센서다. Weight1, `a≈2.36655`로45° 오차에서
점수0.5다. 접촉·거리·Target 보호 gate 없이 접촉 전 자세 준비도 평가한다.
Pad 접촉면의 명목 외향 local+Z와 현재 native pose를 사용하고 전부 tensor로 계산한다.
관측·Distance·Contact hold는 기존17pad를 유지한다. `exclude_fingertips=False`는
이 항만 기존17pad 평균으로 복원하는 비교 옵션이다.

**2026-11-16 signed 진행량 변경:** Clearance와 실거리 Relocation은 개선 시 양수,
악화 시 음수를 반환한다. 현재 Blocker 접촉 pad 수를 곱하는 조건과 영역 설정은 유지한다.

**2026-11-16 기본 Access 변경:** 기본 task는 평가용 Access region을 선반 후방까지 확장한다.
초기 가림 면적·Clearance·성공 판정·GUI 표시가 같은 확장 영역을 사용하며 실제 배치·ray·IK는
유지한다. 학습1·학습3은 후방 확장을 끄고 학습2만 켜서11월15일 비교 조건을 보존한다.

**2026-11-16 기본 Relocation 변경:** 기본 task도 학습1과 같은 거리 감소량 정규화와
예약 목적지·전방 통로의 합집합을 사용한다. 기존 exponential 함수는 보존한다.
학습2·학습3은 비교 조건을 유지하도록 기존 exponential 보상·목적지만 명시적으로 설정한다.
Terminal 보상과 다른 설정은 이번 변경에 포함하지 않는다.

**2026-11-15 독립 비교 학습 3개:** 학습1(Relocation 실거리 정규화+전방 통로),
학습2(Access 후방 확장), 학습3(작은 공통 wrench scale)을 별도 task/config/play로 실행한다.
세 실험의 Terminal 보상만 제외한다. 컴퓨터별 학습·play·영상 명령과
수식은 [비교 실험 실행 문서](../../docs/COMPARISON_EXPERIMENTS_2026-11-15.md)를 따른다.

**2026-11-07부터 사용자 지정 메인 개발·학습 프로젝트다.** 기존 `contact_manipulation`은
비교 구현과 과거 실행 이력으로 보존한다. 공통 PhysX 경로의 오류 조사 기록은
[`docs/TRAINING_LOG.md` 112절](../../docs/TRAINING_LOG.md)을 따른다.

관측·action·모델의 현재 수치 계약과 검증 공백은 같은 기록의 **113–115절**을 따른다.
이는 정적 코드 점검이며 실제 물리 응답의 검증 완료를 의미하지 않는다.
사용자는 정책과 OSC 내부의 F/T 피드백을 모두 요구했다. 현재는 정책에만 보상된 F/T를
전달하며, 실제 6축 load-cell을 이용한 OSC 내부 오차 보정은 아직 구현하지 않았다.

`src/contact_manipulation`의 현재 구현을 독립 복사한 GNN 비교 프로젝트다.
**Actor와 Critic이 동일한 356D 관측값을 입력받는다.** 물체 전용 설정에서는 302D다. 두 모델의
GNN·attention·MLP 가중치는 독립적이며, Critic의 출력은 value1D다.
기존 `contact_manipulation_parallel`은 별도의 MLP 실험이다.

## 원본과의 차이

| 항목 | `contact_manipulation` | 이 프로젝트 |
|---|---|---|
| Actor 물체100D | 보이는 표면에서 추정한 OBB | 동일 |
| Critic 물체100D | 최초 인식 ID의 현재 GT OBB | **Actor와 같은 OBB·가시성·padding** |
| 로봇 관측 | 현재·직전 로봇·F/T·tactile·적용 action 132D | 현재와 직전 각각 상태 89D와 action 12D |
| Actor/Critic 입력 | 각각232D, 기하 값이 다름 | 각각 356D 또는 302D, 전체 값이 같음 |
| 최종 Actor/Critic MLP 은닉층 | ReLU | **ELU** (2026-11-07 비교 설정) |
| Critic observation contract | `tracked_initial_objects_v1` | `actor_observation_v1` |
| Task ID | `Isaac-Contact-Manipulation-UR5e-v0` | `Isaac-Contact-Manipulation-Symmetric-UR5e-v0` |
| 로그 | `logs/rsl_rl/contact_manipulation/` | `logs/rsl_rl/contact_manipulation_symmetric/` |

`policy`, `critic` 관측 그룹의 두 term은 같은 함수와 캐시를 사용한다. Actor의
주기 비전을 켜면 두 모델이 같은 시점의 갱신 결과를 읽는다. 현재 기본값0은
reset-only 비전이다. `env.scene_frame=eef`를 선택하면 매 스텝 물체와 공간을 현재 F/T 센서 기준으로 변환한다.
Reset·부분 reset·terminal snapshot·결측 mask도 두 입력에 동일하게 적용된다.
물리 GT를 이용하는 reward·termination은 기존 연구 규칙을 따른다.

현재 GT Critic checkpoint는 입력 의미가 달라 resume·play에서 거부한다.
이 실험은 새 학습으로 시작한다. 새 checkpoint는 자체 train/resume/play에서 사용한다.

## 유지한 모델과 설정

2026-11-06 통합 브랜치의 원본 코드를 기준으로 복사했다. 이후 차이는 위 표를 따르며,
제어·물리·배치·termination·PPO의 후속 변경은 아래 기록을 따른다. Reward는 아래의
접촉·개선량 기준을 사용한다. 원본 패키지를 import하지 않는다.
Asset과 Isaac Lab checkout은 저장소의 공통 경로를 사용하고, 초기 카탈로그는 독립 복사했다.

| 항목 | 기본값 |
|---|---|
| 모델 | 독립 Actor/Critic, GNN2층·64D(ReLU), role attention, MLP256→128(ELU) |
| Action | sensor-frame wrench6 + Hand6 =12D |
| Observation | 물체 100 + 공간 54 + 로봇 관측 101 × 2 = 356D, 공간을 끄면 302D |
| 물리·OSC / 정책 | 100 Hz / 50 Hz (`dt=0.01`, `decimation=2`) |
| PhysX 접촉 순서 | `solve_articulation_contact_last=True` |
| 기본 렌더링 | 정책 스텝마다 1회, 시뮬레이션 시간 기준 50 Hz (`render_interval=decimation`) |
| Episode / Actor 비전 | 8초 / reset-only (`actor_vision_update_interval=0`) |
| Clutter | 환경당 40개 준비, 최대 15개 배치, 관측 10슬롯 |
| PPO | rollout36, epochs8, minibatches4, γ=.95, λ=.95 |
| LR / KL / entropy | 1e-3 adaptive / .02 / .01 |
| 학습 길이 / 저장 | 최대90,000 iteration / 50 iteration |
| 실행 경로 | 모델 compile=True, transition/support/robot-start CUDA Graph=False |
| Time curriculum | 학습 budget의50%에서 weight0→−.3 |
| Terminal / Arm 과속 종료 | 성공+10·실패 비용0 / Arm6의abs(qdot)>1rad/s |

2026-11-07부터 최종 native MLP의 은닉층만 공식 PPO 예제와 같은 ELU를 사용한다.
GNN node/message/update와 최적화된 edge 커널은 ReLU, attention은 Softmax를 유지한다.
Action mean과 value의 최종 출력은 선형이다. 이전 ReLU checkpoint는 play에서 저장된
activation을 복원하며, ELU 기본 설정으로 ReLU 학습을 그대로 resume하는 것은 계약 검사로 거부한다.

### 2026-11-16 당시 reward·action 설정

아래는 당시 실험 기록이다. 2026-12-21의 접촉 보상과 진행량 가중치는 [Blocker 접촉 보상](#blocker-접촉-보상-2026-12-21)을 따른다.

기존 clearance·relocation 함수와 cfg 선언은 보존하고, Symmetric의 활성 두 term을
현재 Blocker 접촉 pad 수와 직전 control step 대비 signed 변화량을 곱하는 함수로 사용한다.
Relocation은 학습1에서 사용한 실거리 정규화 방식을 기본값으로 적용한다.

| 항목 | 현재 설정 |
|---|---|
| Clearance | `현재 접촉 pad 수 * (Q_clear(t)-Q_clear(t-1))`, weight30 |
| Access region | 후방 X를 선반 지지면 후방까지 확장, 기존 정면 X·좌우 Y 유지 |
| Hand–Blocker distance | **현재**17pad 거리의 `mean(exp(-10*d))`, weight5·Target 보호 gate |
| Pad–Blocker 방향 | `mean(exp(-2.36655*(1-cosine)))`, 손끝5개 제외한12pad 평균·weight1·정면1/45°에서0.5 |
| Blocker relocation | `현재 접촉 pad 수 * clip((d(t-1)-d(t))/(4*step_dt), -1, 1)`, weight30 |
| Contact hold | `BlockerContactHold` 활성, weight3. Clearance·Relocation도 별도로 현재 접촉 pad 수를 사용 |
| Shelf / Target / 일반 물체 비용 | 각각−.5, 기존 수식 |
| Action-rate / Joint velocity | 각각−.03, 기존 clipping·12독립관절 선택 |
| Blocker stability / Time / Terminal | 위 원본 설정 유지 |

Clearance·Relocation weight30과 Contact hold 활성화는 사용자가 수정한 현재 설정이다.
Access 후방 확장과 signed 진행량 변경에서 이 값을 그대로 보존했다.

`Q_clear = 1 - 현재 Blocker 가림 면적 / 초기 가림 면적`이며 signed 값을 유지한다.
기본 `access_region_to_back_wall=True`이며 평가용 최소 X를 `workspace_bounds[:, 0]`로 설정한다.
초기와 현재 가림 면적 모두 이 확장 영역에서 계산하고 성공 판정에도 같은 영역을 쓴다.
생성 sample과 공유 template은 바꾸지 않아 물체 배치·예약 영역·카메라·초기 ray·IK는 유지한다.
Relocation의 `d`는 현재 Blocker OBB 중심에서 예약 목적지와 **전방 통로의 합집합**까지의
최단 XY 거리다. 기준 거리 `4*step_dt`는 제조사 TCP 최대속도4m/s를 사용하며50Hz에서80mm다.
영역 내부나 경계에서는 거리0이고 정지하면 개선량0이므로 새 보상이 없다. 영역이 없거나
기하가 유효하지 않으면 보상0이다. 초기 영역은 새 공유 scene당1회 준비하고 부분 reset에서
재사용한다. 접근 경로나 전체 Blocker footprint의 영역 진입을 보장하는 판정은 아니다.

접촉 pad는 유효한 **Blocker 전용 법선 접촉 합력 norm > 0.01N**인17채널 중 개수다.
새로 접촉한 pad도 즉시1개로 세고, 직전 step 접촉 여부나 Target 보호 gate는 두 새 term에
추가하지 않는다. 개선은 양수, 악화는 음수이며 무접촉·정체는0이다. Relocation의 정규화
변화량은−1~1로 제한하고 접촉 pad 수를 곱하므로 최종 항별 값은 이 범위를 넘을 수 있다.
비접촉 동안에도 비교 기준을 매 control step
갱신하므로 재접촉 시 과거 개선량을 소급 지급하지 않는다. 부분 reset은 해당 행의 초기
가림 품질0과 실제 Blocker 위치로 기준을 다시 잡는다. Native RewardManager가 weight와
control dt를 한 번 곱한다. Distance는 기존 현재 거리 평가를 유지한다.

기존 `mdp.clearance`·`mdp.blocker_relocation`은 그대로 남아 있고, cfg의 기존 선언은
주석으로 보존했다. 새 선언은 `mdp.clearance_contact_progress`와
`mdp.blocker_relocation_distance_progress`를 사용한다. 이전 exponential 진행 함수인
`mdp.blocker_relocation_contact_progress`는 양의 개선량 방식 그대로 보존한다. 변경 이력은
[`TRAINING_LOG.md` 145·156–159절](../../docs/TRAINING_LOG.md)을 따른다.

Action 출력은 Sensor-frame wrench6 + Hand6의12D를 유지한다.
Force10N/Torque1N·m scale, 센서 범위 clipping과 sensor→COM 원점 보정,
Hand scale.5·native joint-limit mapping, 적용 action 이력·action-rate를 그대로 사용한다.
Xid 32 진단을 위해 상태 전이, 물체 지지 판정, 로봇 초기화의 CUDA Graph는 기본으로 껐다.
기존 실행 경로로 비교할 때는 학습 명령 끝에
`env.transition_cuda_graph=true env.support_cuda_graph=true env.robot_start_cuda_graph=true`를 추가한다.

GUI play의 **Debug Visualization**에서 `Access region (yellow)`와
`Relocation regions (purple)`를 각각 켜고 끌 수 있다(기본 OFF).
보상에 사용하는 실제 영역의 윤곽을 초기 선반 지지면보다3mm 위에 표시하며,
새 장면마다 갱신한다. 기본 task와 학습1의 Relocation은 예약 목적지와 전방 통로를 함께
표시하고, 학습2·학습3은 비교 조건대로 예약 목적지만 표시한다.
Access 표시는 기본 task·학습2에서 선반 후방까지 확장하고 학습1·학습3에서는 기존 영역을 쓴다.
OBB·센서와 같은 DebugDraw callback을 사용하며 USD prim이나 물리 형상을 만들지 않는다.
Headless에서는 표시 자원을 생성하지 않는다.

F/T 형상은 Axia80-M20의 외경82mm·높이25.4mm·질량0.30kg(표준 인터페이스 plate 포함)을
사용한다. 미정인 추가 연결 플랜지는 양쪽12.3mm·외경50mm·합계0.04kg의 임시값이다.
전체 tool–hand 간격은50mm로 유지하며 `scene.py`의 `sensor_mount_length`로 조절한다.
`sensor_body_length`·`sensor_mount_radius`·`sensor_mount_mass`는 제조사 센서 assembly,
`sensor_flange_radius`·`sensor_flange_mass`는 추가 플랜지의 반경·총질량이다. 플랜지 길이는
전체 길이에서 센서 높이를 뺀 뒤 양쪽에 나눈다. 센서를 길게 늘려 관성을 바꾸지 않는다.
두 rigid link에 센서 반쪽과 플랜지의 질량·COM·관성을 합성하며 내부 질량 분포는 균일 원통
근사다. F/T·OSC·observation의 원점은 [공식 도면](https://www.ati-ia.com/app_content/Documents/9230-05-1507.auto.pdf)의
Tool Side 면 중심으로, wrist 시작점에서37.7mm다. 형상 중앙의 내부 strain-gauge 위치를
가정한 것이 아니라 이 기준점에서 equivalent joint wrench를 읽는다. 실물 플랜지 길이·질량과
센서 장착 yaw는 추후 측정해야 한다. SI-200-8 범위·분해능과 OSC 내부 피드백 OFF는 유지한다.

비접촉 F/T 검증 [OSC 흔들기 영상](../../docs/videos/ft_compensation_2026-11-08/ft_shake.mp4)은
센서 frame gizmo, 6축 명령·전체 측정·예측 self-load·보상값을 동시에 보여준다. 실제 production
OSC와 Hand action으로21초·2100physics step을 실행했고, 초기 자세 설정 이후 상태를
덮어쓰지 않았다. 보상 후 힘 RMS는약0.028N, 토크 RMS는0.00135–0.00183N·m였다.
이는 비접촉 운동 범위의 검증이며 외력을 가한 교정·실물 노이즈·과부하 검증은 아니다.
원자료는 `logs/diagnostics/ft_compensation_2026-11-08/report.json`, 해석은 학습 기록137절이다.

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/tests/probe_ft_compensation.py \
  --headless --device cuda:0 --force-amplitude .6 --torque-amplitude .012
```

같은 진단의 `--osc-torque-staircase`는 센서 정면 +Z torque를0과양·음 방향
0.001/0.002/0.005/0.01/0.02/0.05/0.1N·m로 바꿔 비교한다.
[회전 시험 영상](../../docs/videos/osc_torque_staircase_2026-11-14/torque_staircase.mp4)에
전체 로봇·회전축 방향 확대 화면·sensor frame gizmo, 명령 토크와 실제6관절 속도,
wrist3 회전각·OSC 및 actuator 제출 토크를 표시한다. 각 단계는 동일 초기 자세·정지 상태에서
시작하며, 단계 중에는 실제 native wrench OSC만 구동한다. 다른 관절 고정이나 자세 PD는 없다.
학습의1rad/s 기준은 표시만 하고, 아래 명령의4rad/s 진단 guard를 넘으면 해당 단계만 끝낸다.
원자료와 단계별 요약은 `logs/diagnostics/osc_torque_staircase_2026-11-14/final/report.json`이다.

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/tests/probe_ft_compensation.py \
  --osc-torque-staircase --headless --device cuda:0 --max-arm-speed 4
```

`--osc-wrench-sweep`는 같은 조건에서 Fx/Fy/Fz/Tx/Ty/Tz를 각각 양·음 방향으로 입력한다.
[6축 입력 영상](../../docs/videos/osc_wrench_sweep_2026-11-14/wrench_sweep.mp4)은
명령·로봇 동작·UR5e6관절 속도·sensor 변위를 동시에 보여준다. Hand는 결합된 채로 유지하고
속도 검증 대상에서는 제외한다. 각 축·입력 크기마다 초기 q·zero qdot를 복원한다.
4rad/s 속도 guard 또는 초기 sensor 위치에서0.25m 변위 guard는 해당 단계만 중단한다.
학습의1rad/s 기준은 참고선이며 native joint velocity limit과 별도로 비교한다.
원자료·매 physics step의6관절 속도 CSV·단계별 관절 요약 CSV는
`logs/diagnostics/osc_wrench_sweep_2026-11-14/final/`에 저장한다.

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/tests/probe_ft_compensation.py \
  --osc-wrench-sweep --headless --device cuda:0 --max-arm-speed 4 \
  --force-levels .1 .5 1 2 5 10 --torque-levels .001 .005 .01 .05 .1 .5 1
```

같은 진단의 `--tactile-scan`은 Palm1·Thumb4·나머지 손가락 각3개, 총17개 pad를
차례로 접촉·분리한다. [Tactile 영상](../../docs/videos/tactile_contact_2026-11-08/all_pads.mp4)에
손 전체·접촉부 확대, 실제17채널 ON/OFF와 법선 합력 그래프를 표시한다. 학습과 같은
grouped `ContactSensor`·`SensorReader`를 사용하며 기준은 합력 크기 `>0.01N`이다.
별도의 probe-only contact view로 실제 시험 구 접촉도 대조한다. 기존 영상은 물리 100 Hz로
기록했고 정책 50 Hz 표본도 구분하며, 영상은 25 fps다. 외부 시험 구만 native prismatic drive로
움직이고 각 pad 시험 사이에만 초기 자세를 복구한다. 표시용 marker에는 물리 schema가 없다.
원자료는 `logs/diagnostics/tactile_contact_2026-11-08/report.json`, 결과는 학습 기록138절이다.
같은 지름3mm 구로17개 모두 OFF→ON→OFF를 확인했다. 총51초·5100physics 표본이며,
접촉 peak는0.0825–0.2092N이었다. 앞선 지름6mm 구에서는 Little3가 감지되지 않았으므로
모든 접촉 위치·물체 크기의 감지 보장으로 해석하지 않는다.

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/tests/probe_ft_compensation.py \
  --tactile-scan --headless --device cuda:0
```

[UR5e·F/T·Hand 결합 OSC 밀기 영상](../../docs/videos/osc_hand_push_2026-11-08/osc_push.mp4)은
production `SensorFrameWrenchAction`과 실제 articulation으로300g box를85.80mm 민7.6초
시험이다. 기본 마찰0.5/0.5·최대 수평 힘1.8N·Hand fraction0.15를 사용했고, 초기 배치 이후
guide·외부 body force·상태 덮어쓰기는 없다. Scripted6D wrench에 진단 angular PD0.5/0.02로
만든 torque를 더했으며 production OSC 내부 F/T feedback은 계속 OFF다. 학습 policy가 아니다.
최대 물체 기울기0.01978°·Hand 목표 오차0.4342°·URDF 한계 위반0이었다.
**접촉은 중지·엄지의 부모 링크에서 발생했고17개 tactile은 모두 OFF였다.** 영상에도 이 실제
binary를 표시한다. Pad 접촉 coverage 검증으로 확대하지 않으며 collider는 바꾸지 않았다.
원자료는 `logs/diagnostics/osc_hand_push_2026-11-08/report.json`, 예비 실행과 한계는
학습 기록139절을 따른다.

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/tests/probe_ft_compensation.py \
  --osc-push --headless --device cuda:0 --push-force 1.8 --push-hand-fraction .15 \
  --push-orientation-kp .5 --push-orientation-kd .02
```

Hand는 PhysX mimic parsing을 끄고12개 회전 관절을 모두 공식 `ImplicitActuatorCfg`의
position drive로 구동한다. `UrdfCoupledHandAction`은 공식 `JointPositionToLimitsAction`의
6개 목표각을 재사용하고, 원본 URDF의 multiplier·offset을 체인 전체에 누적해
`q_i_target = multiplier_i * q_motor_target + offset_i`로12개 목표각을 생성한다.
기준은 접촉으로 밀린 측정각이 아니라 명령 목표각이다. URDF 해석·관절 ID 조회는 초기화 때
한 번 수행하며, rollout은 환경 전체의 GPU tensor 연산과 공식 position-target API만 사용한다.

**2026-11-19 Hand 초기 자세:** raw action 0에 해당하는 자세로 시작한다.
6개 구동 관절의 URDF 연동 허용 범위 중간값을 구하고 multiplier·offset으로
12개 관절의 기본 각도를 설정한다. 실제 reset·position target·IK 충돌 검사가
이 기본 자세를 함께 사용한다. 기존 초기값 0rad는 raw action −2에 해당했다.
학습 중이므로 실행·테스트 없이 수정했으며 다음 실행부터 적용된다.

모든 Hand drive의 초기 PD는20/1, 임시 armature는0.0001kg·m²이며, 원문 URDF의 위치·속도·
effort 상한(1N·m)은 보존한다.
Startup의 master soft position limit 교집합·관측 가능한 Hand6관절·17개 tactile 링크·충돌 형상·
센서 설정도 유지한다. 현재 물리 200 Hz, 정책 50 Hz, 로봇 solver 32/1을 사용한다.
이는 물리적인 기어 제약 대신 목표각 연동과12개 drive를 쓰는 대체 모델이다. 실제 각도의
연동 등식은 강제하지 않으며, 추가 drive로 기존6모터 모델보다 유지력이 커질 수 있다.
현재 구조의 checkpoint를 읽을 수 있어도 구동 동역학이 바뀌므로 이전과 같은 조건의 재생은 아니다.
접촉 유지력·관절 한계 위반·실제 전달 힘은 별도 물리 검증이 필요하다.
변경 전 compliant mimic의 접촉 문제는 `docs/TRAINING_LOG.md` 111·118절,
새 구동 경로와 검증은119절을 따른다.
공유 진단 스크립트 `src/contact_manipulation/tests/probe_hand_contact.py`에
`--package contact_manipulation_symmetric`를 추가하면 이 프로젝트의 실제 설정을 측정한다.

Armature 반영 후 [300g 전체 손 이동 밀기 영상](../../docs/videos/hand_armature_push_2026-11-08/all_fingers.mp4)은
현재 native PD20/1·effort1N·m·armature0.0001을 사용해 다섯 배치를 다시 촬영한40초 영상이다.
이 조건에서 최대 관절 하한 위반은0.00630°, 상자 이동은75.16–89.42mm였다. 이전0rad
hard-stop 시험과 비교하며 중간 flexion·실물 Hand 검증으로 확대하지 않는다. 원자료와 재현
명령은 `logs/diagnostics/hand_armature_push_2026-11-08/`, 해석은 `docs/TRAINING_LOG.md`136절이다.

고정 박스에 손가락을 누르는 검사는 다음과 같이 실행한다. `--finger`는
`index`, `middle`, `ring`, `little`, `thumb` 중 하나다. 선택 손가락만 닫고, 박스는 초기 배치
후 움직이지 않는 kinematic body다. 총8초: 열린 상태1초·누르기4초(2초 ramp+2초 hold)·
재개방2초·열린 상태1초다.

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation/tests/probe_hand_contact.py \
  --package contact_manipulation_symmetric --fixed-obstacle --finger index \
  --target-flexion 1 --ramp-steps 200 --settle-steps 100 --plateau-steps 400 \
  --return-to-open-steps 200 --release-steps 100 --headless --device cuda:0 \
  --output /tmp/hand_fixed_index.json
```

명령에 `--video-output /tmp/hand_fixed_index.mp4`를 추가하면 공식 Camera 두 대로
전체 손과 접촉 부위 확대 화면을25fps·실시간 속도로 녹화한다. 선택 손가락은 청록색,
고정 박스는 주황색으로 표시하고, 관절각·접촉 여부·URDF 하한 위반각을 영상에 넣는다.
Camera 활성화는 자동이며 물리 설정과800step 제어 순서는 유지한다.
[다섯 손가락 접촉 영상](../../docs/videos/hand_fixed_contact_2026-11-07/all_fingers.mp4)은
검지·중지·약지·소지·엄지 순서로 각각8초씩 구성한다.
[접촉 힘 표시 영상](../../docs/videos/hand_fixed_contact_2026-11-07/all_fingers_with_force.mp4)은
프레임 시점의 박스 전체·접촉 링크별 법선 합력을N으로 표시한다. 마찰력과 개별 접촉점의
힘은 포함하지 않는다. 기존 RGB·측정 JSON으로 만들었으며 물리 시험을 다시 실행하지 않았다.

움직이는300g 물체 밀기는 `--push-object --mass .3`을 사용한다.80×24×60mm dynamic
박스를 수평 지지면에 놓고 기본 재질의 정지·동마찰계수0.5/0.5를 사용한다. 지지면은
GPU 접촉 필터가 지원하는 kinematic rigid body이며 움직이지 않는다. 손 기부를 고정하고
각 손가락의 초기 밀기 방향을 수평으로 맞춘다. Hand 자중은 제외하고 박스에만 중력을
적용하므로 UR5e·OSC·정책을 포함한 시험은 아니다. PD·effort·URDF 관절 한계는 유지한다.

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation/tests/probe_hand_contact.py \
  --package contact_manipulation_symmetric --push-object --mass .3 --finger index \
  --target-flexion 1 --ramp-steps 200 --settle-steps 100 --plateau-steps 400 \
  --return-to-open-steps 200 --release-steps 100 --headless --device cuda:0 \
  --output /tmp/hand_push_index.json --video-output /tmp/hand_push_index.mp4
```

영상의 힘은 손가락과 박스 사이 법선 합력이며 바닥 지지력을 제외한다. 물체의 초기
위치 대비 XY 변위·기울기와 손–지지면 접촉도 별도로 기록한다.
[300g 물체 밀기 영상](../../docs/videos/hand_push_300g_2026-11-07/all_fingers.mp4)은
다섯 손가락을 각각8초씩 촬영했다. 일부 물체 이동에도 관절 하한 위반이 남았으므로
정상 구동으로 판정하지 않는다. 최종 수치와 지지면 필터 보완 과정은 `docs/TRAINING_LOG.md`123절이다.

손가락 자세 목표를 유지하고 손 전체로 밀려면 `--translate-hand --target-flexion 0`을 쓴다.
12관절의 목표는 전 구간0rad이고, floating Hand 기부를 native 외부 prismatic joint/drive로
100mm 전진2초·유지2초·복귀2초시킨다. 앞뒤 정지1초씩을 포함해 총8초다. 실제 관절각이나
root pose를 매 step 덮어쓰지 않으므로 접촉에 의한 자세 변형이 그대로 나타난다.
Hand PD20/1·effort1N·m는 유지하며, 이동 장치의 drive20,000N/m·500N·s/m·200N과 구분한다.

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation/tests/probe_hand_contact.py \
  --package contact_manipulation_symmetric --push-object --translate-hand \
  --mass .3 --finger index --target-flexion 0 --translation-distance .1 \
  --ramp-steps 200 --settle-steps 100 --plateau-steps 400 \
  --return-to-open-steps 200 --release-steps 100 --headless --device cuda:0 \
  --output /tmp/hand_translate_index.json --video-output /tmp/hand_translate_index.mp4
```

[손 전체 이동 밀기 영상](../../docs/videos/hand_translate_300g_2026-11-07/all_fingers.mp4)은
물체300g·기본 마찰0.5/0.5에서 검지·중지·약지·소지·엄지 앞의 다섯 초기 배치를 촬영했다.
전체 손이 움직여 이웃 손가락도 접촉하므로 손가락 단독 성능 비교는 아니다. 영상에는
법선 접촉 합력(마찰력 제외), 실제 관절각, 목표·실제 기부 이동과 자세 오차를 표시한다.
목표각을 유지해도 검지·중지에서 약51°의 역꺾임이 재현됐다. 상세 기록은124절을 따른다.

위 명령에 `--hand-stiffness 50` 또는 `--hand-stiffness 100`을 추가하면 진단용으로
복사한 Hand actuator의12관절 stiffness만 변경한다. 옵션을 생략하면 production 값을
상속한다. Damping·effort·관절 한계·기부 이동 drive는 유지하고 실제 native gain을 JSON에
기록한다. 학습용 `scene.py`의 actuator 설정은 변경하지 않는다.
[Stiffness20·50·100 비교 영상](../../docs/videos/hand_stiffness_2026-11-07/comparison.mp4)은
다섯 배치의 같은 시점을 나란히 표시한다. Kp20은 기존 녹화를 재사용하고50/100을 새로
촬영했다. Damping1·effort1N·m를 유지한 이 조건에서는 역꺾임이 해결되지 않았다.
실제 적용값·정량 결과와 검증 범위는 `docs/TRAINING_LOG.md`125절을 따른다.

비교 repo의 gain으로 effort 상한을 비교하려면 같은 명령에
`--hand-stiffness 1.2 --hand-damping .06 --hand-effort-limit 1` 또는
`--hand-effort-limit 10`을 지정한다. 세 옵션 모두 진단용 복사 actuator에만 적용한다.
URDF 원본 effort1N·m는 기록에 유지하므로10N·m 실행의 source effort 일치 검사는
의도적으로False다. 실제 backend 상한이 요청한10N·m인지 별도로 확인한다.
[Effort1·10 비교 영상](../../docs/videos/hand_effort_2026-11-07/comparison.mp4)은 왼쪽1·오른쪽10,
Kp1.2·Kd0.06 고정이다. 다섯 배치에서 상한을 높여도 역꺾임이 개선되지 않았다.
최초 준비 중 CUDA719 실패와 정상 재실행 자료는 분리 보존했다. 상세는126절을 따른다.
진단은 `.startup.json`과 오류 발생 시 error JSON의 CPU `partial` 자료도 남긴다.

원인 분리에는 `--hand-armature .0001`, `--hand-self-collision off`,
`--hand-velocity-limit 1000`을 각각 별도 실행에 사용한다. 마지막 값은 속도 제약의 영향을
분리하는 진단용이며 학습 설정의 권장값이 아니다. 모든 옵션은 복사한 진단 설정에만
적용한다. JSON의 `native_joint_properties`에는 실제 backend의 `drive_type`
(0=None,1=Force,2=Acceleration)·armature도 기록하고, 매 sample의
`native_joint_targets_rad`를 제출 목표와 비교할 수 있다. 원인 비교 결과는
`docs/TRAINING_LOG.md`127절을 따른다.

2026-11-07 실제 GPU 검사에서 검지·약지·소지·엄지의 역꺾임이 재현됐다. 새 Drive 방식이
이를 해결했다고 판단하지 않는다. 수치·초기 배치 보완 과정은 `docs/TRAINING_LOG.md`120절,
[관절각 그래프](../../docs/figures/hand_fixed_obstacle_2026-11-07.png)를 따른다.

## Isaac Lab 기본 학습 흐름

```text
scripts/train.py
  → AppLauncher → Gym task 등록 → Hydra 설정
  → gym.make → ManagerBasedRLEnv와 native managers
  → RslRlVecEnvWrapper → OnPolicyRunner.learn()
  → 공식 PPO의 rollout 수집 → GAE/return → minibatch update → checkpoint
```

실행 흐름은 저장소의 `IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py`와 같다.
모델·하이퍼파라미터는 이 연구의 설정을 사용한다. 환경 step/reset override나 자체 PPO·
rollout storage·GAE·update loop는 추가하지 않는다. 기존 Time curriculum은 공식
CurriculumManager를 사용하고, 센서 모니터는 native logger의 기록 경로에 연결한다.
Checkpoint helper는 관측 계약을 검사한 뒤 공식 runner의 load를 호출한다.

RolloutStorage는 한 개이며 `policy`, `critic`을 각각 저장한다. 두 tensor의 값은 같고,
shape은 `[36, num_envs, 255]`이며 물체 전용 설정에서는 마지막 차원이 201이다. Actor/Critic의 encoder·attention·MLP 파라미터는 공유하지 않는다.

## 실행

Isaac Lab Python 환경에서 저장소 루트를 기준으로 실행한다. 스크립트가 자체 패키지 경로를
등록하므로 editable install은 선택 사항이다.

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/scripts/train.py --num_envs 4 --headless
```

한 iteration 실행 검사:

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/scripts/train.py \
  --num_envs 4 --max_iterations 1 --headless --run_name symmetric_smoke
```

본 학습과 재생:

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/scripts/train.py --num_envs 1024 --headless

./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/scripts/play.py \
  --checkpoint logs/rsl_rl/contact_manipulation_symmetric/<run>/model_0.pt --num_envs 4
```

Asset 위치 등은 원본과 같은 `CONTACT_MANIPULATION_*` 환경변수를 사용한다.
현재 스폰은 `spawn_rules.generation_mode="sequential"`이다. Target 배치 → 폭 기반 Clearance →
10–50% 정면 가로폭을 가리는 Blocker → Clearance 옆 빈 목적지 최소1개 → 주변 물체 순서로
직접 생성한다. 목적지와 초기 Blocker의 앞은 선반 정면까지 비우고, 목적지 yaw는 초기
Blocker와 독립적으로 뽑는다. 최종 단계에서는 기본 15개를 요청하며 빈 공간·종류 균형에 따라
수용 가능한 수에서 멈춘다. 최소 수 미달은 생성 결과 metadata에 기록한다.

한 장면의 배치·초기 ray 관측은 전체 환경이 공유한다. 부분 reset은 이를 재사용하며 로봇
자세만 새로 샘플링하고, 전체 장면을 교체할 때 배치1회·ray query1회를 수행한다. 사전 역할
카탈로그·FFT·MILP나 배치를 다시 뽑는 조건 반복은 사용하지 않는다. 배치 기하는 CPU,
물체 메시 ray cast와 batched IK는 CUDA다. Actor 관측 물체는 최대10개로 유지한다.
재배치 보상 영역도 새 생성기가 확보한 목적지를 사용한다. 적용·검증 기록은144절이다.

## 검증

새 순차 생성 규칙의 한 장면과 단계별 시간·이미지 기록:

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/tests/probe_sequential_spawn.py \
  --headless --device cuda:0 --seed 0
```

학습용 reset과 같은 배치 생성 코드를 호출하는 단계별 진단이다. Target부터 순서대로 생성하고,
Clearance 옆 재배치 영역과 그 앞 통로를 비운다. `docs/figures/sequential_spawn_2026-11-08/`에
9단계 PNG·모음 이미지·시간 CSV·검증 JSON을 저장한다. 배치는 CPU 기하 계산, ray cast·IK는
CUDA를 사용한다. 초기 구현의25물체 예시·실측은 학습 기록140절에 보존하며,
아래 최신 규칙의 변경점과 제한은141절을 따른다.

서로 다른 배치30개를 같은 고정 자원으로 연속 생성하는 최신 예시:

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/tests/probe_sequential_spawn.py \
  --headless --device cuda:0 --seed 0 --num-layouts 30 --timing-repeats 0 \
  --output docs/figures/sequential_spawn_layouts30_blocker_front_2026-11-08
```

물체는 각 배치에서 최대 15개다. 치울 영역은 왼쪽만·오른쪽만·양쪽 중 가능한 조합을 선택하며
최소1개다. Target–Blocker 깊이 간격은 목적지 공간이 성립하는 연속 구간에서 랜덤화한다.
주변 물체는 연속 yaw를 사용하고, 목적지 yaw는 초기 Blocker yaw와 별도로 정한다.
Blocker의 초기 회전 OBB 앞면부터 선반 정면까지도 비운다. 폭은 전체 OBB/실제 형상 폭에
좌우3mm 여유를 더하며, 이 통로는 분홍색으로 표시한다.
`layout_01`–`layout_30`의 top-view·사선 이미지와
전체 모음, 단계별 시간 CSV를 저장한다. 이 규칙은 현재 학습 reset에도 연결되어 있다.
최신 변경점·검증·실측은 학습 기록143절, 목적지 수·간격 변경은142절,
이전 양쪽 목적지 필수 예시는141절을 따른다.

CPU 검사는 `tests/test_mdp.py`, `tests/test_learning.py`에 있다. 관측 전체 값의 일치,
GT 기하의 입력 차단, 부분 reset·terminal tensor 보존, 주기 비전·mask 일치, 단일 native
RolloutStorage와 PPO update, 독립 모델 가중치, checkpoint 계약을 검사한다.
실제 실행 결과와 범위는 [학습 기록](../../docs/TRAINING_LOG.md)을 참고한다.

최초 생성 시 검증(2026-11-06, 원격 변경 재동기화 이전): 전체550개 검사 중527개 통과·CUDA/Kit 전용23개 생략. 새 production
train에서4환경·1 iteration과 checkpoint 저장을 완료했다. 저장 checkpoint의 실제16step
재생에서도23회 auto-reset을 포함해 두 관측의 `[4,232]` 전체 값이 bit-exact하게 일치했다.

최신 reward 동기화 후 검증(2026-11-06): MDP491개·learning76개, 전체567개 중544개 통과·
CUDA/Kit 전용23개 생략.4환경·1 iteration의 native 학습과 새 checkpoint 저장을 완료했으며
`Episode_Reward/blocker_relocation`의 실제 지급을 확인했다.
새 checkpoint의16step 재생에서도20회 auto-reset 전후의 두 관측 전체 값이 일치했고,
실제 reward 함수 연결·weight와 초기 재배치 영역의 준비를 확인했다.
