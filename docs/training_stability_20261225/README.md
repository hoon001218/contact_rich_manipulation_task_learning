# 로컬 학습 중단과 반복 조작 보상 검토

2026-12-25 KST · 브랜치 `261215` · 비교 기준 `6b09374` · 드라이버 580.173.02 → 580.196.11

검토 후 Symmetric 기본 모드에 [에피소드 기록 기준 보상](../../src/contact_manipulation_symmetric/README.md#로컬과-서버의-실험-설정-전환)을 적용했다. 아래 비교의 기존 방식은 `thumb`, 재진입 감점은 `thumb_reentry`, 리셋부터 기록을 적용한 방식은 `thumb_record`다. [CPU 검사](check_side_switch.py)로 기존 1,536개 에피소드의 기하량과 파지 게이트를 새 코드에 입력한 결과 329,265개 전이에서 독립 수식과의 최대 절대 오차는 2.22×10⁻¹⁶이었다. 이 검사는 저장된 궤적을 재채점한다.

## 1. 로컬 학습 중단부터 해결하기

**새 커널에서 R580 드라이버를 업데이트한 후에도 Xid 32가 재발했다.** [장비 교차 시험과 환경 CUDA Graph 비교](#다음-로컬-진단-순서)를 우선한다. 로컬에서 반복된 오류를 세 종류로 구분했다.

| 로컬에서 관측한 사건 | 근거와 판단 |
|---|---|
| [12/05 DiffIK](../../logs/diagnostics/diffik_xid32_2026-12-05/kernel.log), [12/14 OSC](../../logs/diagnostics/symmetric_xid32_2026-12-14/kernel.log) | 같은 GPU에서 Xid 32와 같은 인터럽트 값이 기록됐다. PCIe를 통한 명령 전달 문제를 우선 의심할 근거다. |
| [12/09 1,024환경](../../logs/diagnostics/symmetric_xid31_2026-12-09/kernel.log), [12/25 2,048환경](../../logs/diagnostics/symmetric_xid31_2026-12-25/kernel.log) | Xid 31과 PhysX 700. 각각 GPU 가상 주소 읽기와 쓰기 실패다. 두 경우의 관성 및 과속 종료 설정이 다르다. |
| [12/21~22 리셋 관련 기록](../CONTEXT.md#2026-12-22-로컬-학습-중-cuda-인덱스-오류) | Xid 69와 별개로 Xid 43에서 PyTorch 인덱스 범위 오류가 있었다. 당시 두 런은 모두 167회까지 기록했다. 이 경우에는 같은 스텝 부근의 인덱스와 CUDA 실행 순서도 조사한다. |

[NVIDIA의 Xid 분류](https://docs.nvidia.com/deploy/xid-errors/latest/analyzing-xid-catalog.html)에서는 31의 원인으로 앱, 드라이버, 하드웨어를 모두 열어 둔다. 32는 주로 PCIe 통신 품질과 관련된다. 12/25 00:35의 gnome-shell Xid 13 등 학습 프로세스 외의 기록도 있다. 같은 GPU를 사용한 다른 프로세스도 영향을 받을 수 있으므로 독립적인 하드웨어 고장 증거로 세지 않는다.

### 로컬 장기 런과 최근 중단 비교

10월 이후 로컬 `contact_manipulation*`의 [TensorBoard 255개](../../logs/diagnostics/local_history_20261225/local_runs.csv)를 [커널 Xid 기록](../../logs/diagnostics/local_history_20261225/xid.log)과 대조했다. 시간은 런 폴더의 시작 시각부터 마지막 에피소드 길이 기록까지다. 같은 Python PID의 Xid가 시작 시각부터 마지막 기록 후 10분 사이에 있으면 연결했다. Xid 없음은 학습 목표까지 완주했다는 뜻으로 사용하지 않는다.

| 시작일 | 환경 수 | 기록 시간 | 마지막 iteration | 동일 PID의 Xid |
|---|---:|---:|---:|---|
| 11월 10일 11:21 | 1,024 | 96.21 h | 76,463 | 없음 |
| 12월 1일 15:21 | 1,024 | 71.57 h | 52,109 | 없음 |
| 12월 19일 23:17 | 2,048 | 39.07 h | 13,701 | 69 |
| 12월 23일 16:46 | 2,048 | 16.57 h | 5,953 | 없음 |
| 12월 24일 09:21 | 2,048 | 10.50 h | 3,684 | 없음 |
| 12월 24일 23:35 | 2,048 | 2.12 h | 734 | 31 |
| 12월 25일 17:18 | 2,048 | 0.82 h | 148 | 32 |
| 12월 25일 18:24 | 2,048 | 1.07 h | 244 | 32 |
| 12월 25일 19:51 | 2,048 | 0.52 h | 17 | 31 |

10월 20일 학습 PID 1432859에서 이미 Xid 31과 `FAULT_PDE ACCESS_TYPE_VIRT_WRITE`가 기록됐다. 이후 11월 10일~12월 3일 시작한 1,024환경 21개 런은 합계 약 493.5시간에 해당 PID의 Xid가 없었다. 같은 유형의 오류가 간헐적으로 발생해 왔고, 12월 24일 밤 이후 짧은 시간에 연속으로 발생한 점이 이번 변화다. 잠재 원인이 하나인지는 미확인이다.

[2,048환경의 초반 비교](../../logs/diagnostics/local_history_20261225/early_stats.csv)에서 12월 24일 오전과 25일 마지막 런의 iteration 17까지 누적 완료 에피소드는 982,735개와 982,932개였다. 리셋 부하의 근사치로 보면 0.020% 차이다. 24일 밤 추가 관성 런은 3,253개에 불과했지만 이후 Xid 31이 발생했다. 리셋 수만으로 최근 집중 발생을 설명하기 어렵다. 당시와 이번 오류 런에서 초기 자세 선택, IK, 충돌 검사 관련 함수 9개 본문이 동일했다. GPU 실행 순서와 시드에 따른 배치, 메모리 사용의 차이는 남는다.

우선 동일 본체에서 이전 학습 코드와 현재 시스템의 조합을 시험한다. [12월 24일 오전 설정](../../logs/rsl_rl/contact_manipulation_symmetric/2026-12-24_09-21-30/params/env.yaml)에 맞춰 `8172daf`의 Symmetric 소스에 해당 런이 저장한 미커밋 소스 변경까지 적용했다. 변경된 파일 4개의 Git 객체 해시 앞자리 일치와 설정 테스트 16개 통과를 확인했다. 환경 2,048개, 시드 8115, `thumb_early`, 환경 그래프 세 항목 활성 상태로 시작한다. 로컬의 현재 Isaac Lab과 에셋 경로를 공유하며 당시 커널, 드라이버, Nucleus 원본의 시점까지 복원하지는 않는다.

저장소 루트에서 기존 Isaac Lab 학습 환경을 활성화하고 아래 명령을 사용한다. [실행본](../../logs/diagnostics/local_history_20261225/control_1224/run_control.sh)은 로컬에만 있고 로그도 그 폴더의 `logs/`에 따로 쓴다. 실행본의 버전은 `SOURCE.txt`와 [기록된 소스 변경](../../logs/diagnostics/local_history_20261225/recorded_source.patch)으로 확인한다. 상위 저장소의 Git HEAD와 다르다.

```bash
bash logs/diagnostics/local_history_20261225/control_1224/run_control.sh
```

현재 시스템에서 같은 코드가 반복적으로 조기 중단되면 카드와 본체의 교차 시험을 우선한다. 다시 장시간 유지된다면 현행 코드와 이전 코드의 차이를 한 가지씩 분리한다. 한 번의 통과로 원인을 확정하지 않는다.

### 12월 26일 로컬 학습 정지

12월 25일 20시 50분 대조 런은 22시 17분에 종료 코드 0으로 끝났다. 이번에 정지한 [22시 21분 런](../../logs/rsl_rl/contact_manipulation_symmetric/2026-12-25_22-21-12/params/env.yaml)은 2,048환경, 시드 1390, `thumb_record_early`, `--armature` 조건이다. 외력 분할과 환경 CUDA Graph 3종을 껐다. 12월 26일 10시 26분 08초 KST에 4,017회 기록이 끝났다. 직전 118회에 모든 스칼라가 유한했다. 마지막 회차의 수집·학습 시간 합은 11.05초, 해당 구간 중앙값은 10.92초였다. 주변 물체 수 증가가 시작되는 5,000회 이전이다.

| 증거 | 관찰 |
|---|---|
| [GDB 스택](../../logs/diagnostics/symmetric_stall_20261226_102608/threads.txt) | 메인 스레드 85832는 `physxFetchResults` → `waitForCompletion`에서, 86275는 `NpScene::fetchResults`에서 대기했다. 86272는 `processNewEdges` → `mergeIslands` → `mergeIslandsInternal`에서 Python 신호 처리기로 들어갔다. 해당 빌드의 위치는 `PxsIslandSim.cpp:1863`이다. |
| [스레드별 실행 시간](../../logs/diagnostics/symmetric_stall_20261226_102608/activity.txt)과 [GPU 사용량](../../logs/diagnostics/symmetric_stall_20261226_102608/pmon.txt) | 12초간 메인 스레드의 CPU 실행 시간 증가는 0초, 86272는 약 12초였다. 학습 프로세스의 GPU 메모리는 14,996 MiB였다. |
| [작업 스레드 신호 표본](../../logs/diagnostics/symmetric_stall_20261226_102608/thread_signals.txt) | GDB 분리 후 3,000회 읽은 결과 SIGSEGV 대기 상태 477회, 차단 상태 307회였다. 수치는 상태 표본 수이며 오류 발생 횟수는 알 수 없다. |

[PhysX 공개 코드](https://github.com/NVIDIA-Omniverse/PhysX/blob/main/physx/source/lowlevel/software/src/PxsIslandSim.cpp)에서 이 함수는 새 물리 연결에 따라 두 그룹의 노드와 연결 정보를 합친다. 공개 코드와 설치된 빌드의 줄 번호는 다를 수 있다. [로컬 AppLauncher](../../IsaacLab/source/isaaclab/isaaclab/app/app_launcher.py#L163)는 SIGSEGV를 Python 콜백으로 등록한다. [Python의 신호 처리 설명](https://docs.python.org/3.11/library/signal.html#execution-of-python-signal-handlers)에 따르면 네이티브 코드의 동기 오류에서 같은 명령으로 복귀하면 신호가 반복될 수 있다. 메인 스레드는 물리 계산을 기다리고 있어 Python 콜백 처리도 지연될 수 있다. 이 조합으로 오류가 터미널에 출력되지 않고 정지한 현상을 설명할 수 있다.

이 런이 시작된 뒤 커널에서 Xid, OOM 종료, PCIe 오류를 찾지 못했다. PhysX가 잘못된 메모리를 참조하게 된 최초 원인이나 특정 물체·환경 ID는 확인하지 못했다. 제어 보상, 장비, PhysX 자체 결함 중 하나로 단정하지 않는다.

**복구와 재현**. 사용자 요청으로 현재 프로세스를 유지했다. 나중에 종료를 결정하고 자원이 반환된 뒤에만 아래 명령으로 복구한다. [마지막 체크포인트](../../logs/rsl_rl/contact_manipulation_symmetric/2026-12-25_22-21-12/model_4000.pt)는 CPU에서 읽었고 저장된 532개 텐서는 모두 유한했다. 4,001~4,017회는 저장되지 않았다. 실행 중인 RSL-RL은 재개 시 추가 학습 횟수를 받으므로 최초 0~4,000회 이후 85,999회를 지정한다. 첫 표시 번호는 4,000으로 반복될 수 있다. 시뮬레이터 상태와 장면은 새로 초기화되므로 같은 시드로도 정확한 오류 장면이 복원되지는 않는다.

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/scripts/train.py \
  --headless --num_envs 2048 --armature --seed 1390 \
  --resume --load_run 2026-12-25_22-21-12 --checkpoint model_4000.pt --max_iterations 85999
```

같은 위치에서 반복되면 동일 체크포인트로 1,024환경을 별도 진단한다. 환경 수를 바꾸면 물리 객체·접촉 쌍 규모와 PPO 배치 크기가 동시에 달라진다. 원인 분리는 가능한 한 같은 조건으로 다른 장비에서도 반복해 같은 오류 스택이 나타나는지 비교한다.

### 20시 50분 대조 런의 중간 결과

22시 10분 27초 KST 기준 시드 8115의 대조 런은 336회, 80.28분까지 진행했다. [런별 비교 CSV](control_exposure.csv)는 각 런의 TensorBoard 기록을 같은 iteration에서 비교한다. 완료 에피소드 누계는 `Task_Count/completed`에서 추정한 값이며 리셋 함수 호출 횟수와 구별한다.

| 12월 25일 시작 | 시드 | 모드 | 환경 CUDA Graph 3종 | 마지막 기록 | GPU 오류 |
|---|---:|---|---|---:|---|
| 17시 18분 | 6862 | thumb_record | 켬 | 148 | Xid 32 |
| 18시 24분 | 8831 | thumb_record | 켬 | 244 | Xid 32 |
| 19시 51분 | 5494 | thumb_record | 끔 | 17 | Xid 31 |
| 20시 50분 | 8115 | thumb_early | 켬 | 336 | 관찰 시점까지 없음 |

18시 24분과 20시 50분은 커널, 드라이버, 2,048환경, 100 Hz, 외력 분할, 환경 그래프 설정이 같다. 244회까지 약 1,521,940개와 1,623,708개 에피소드를 완료했다. 대조 런에서 6.7% 더 많아 리셋량 감소로 설명하기 어렵다. 원본인 12월 24일 오전 런과 대조 런의 300회 누계 차이는 0.48%였다.

대조 런은 시간 비용을 처음부터 −0.05로 적용한다. 중단된 세 런은 45,000회까지 시간 비용이 없고 진행 기록 갱신 연산이 추가된다. 네 런의 244회 이내 각 관측 구간에서 Clearance와 Relocation 보상은 모두 0이었다. 지급액 차이로 중단을 설명할 근거는 약하다. 기록 기능 도입 전에도 12월 24일 밤 시작한 런은 734회 후 Xid 31이 발생했다.

장시간 문제가 없으면 현행 소스에서도 시드 8115와 같은 물리·그래프·시간 비용 설정으로 재현하고, 진행 기록 계산만 분리해 비교한다.

### 환경 그래프를 끈 후 20시 22분 Xid 31

[직전 런과 설정 비교](../../logs/diagnostics/symmetric_xid31_2026-12-25_202235/params.diff)에서 환경 그래프 세 항목이 모두 꺼졌고 시드가 8831에서 5494로 변경됐다. 로컬 커널과 드라이버는 6.8.0-163, 580.196.11로 동일하다. 2,048환경에서 Actor·Critic 컴파일은 켜져 있었다.

- 20:22:05.964에 [마지막 로그](../../logs/diagnostics/symmetric_xid31_2026-12-25_202235/tb_summary.csv)는 iteration 17, 평균 에피소드 2.08스텝, 팔 과속 종료 100%였다. 3,654개 스칼라는 모두 유한했다. `model_0.pt`만 있으며 CPU에서 CRC와 532개 텐서 유한성을 확인했다.
- 20:22:35.784에 [커널](../../logs/diagnostics/symmetric_xid31_2026-12-25_202235/kernel.log)이 학습 PID 41674의 Xid 31, `FAULT_PDE ACCESS_TYPE_VIRT_WRITE`를 보고했다. 20:22:36 [Kit](../../logs/diagnostics/symmetric_xid31_2026-12-25_202235/kit_error.log)은 GpuRigidBodyView에서 불법 메모리 접근을 보고하고 종료를 시작했다. 20:29에도 PID가 GPU 메모리 13,188 MiB를 점유했다. 사고 직전 GPU 시계열은 없다.
- Python에서 `_randomize_episode_starts`가 호출한 `_sample_robot_starts`의 `actual.reshape(-1, 3)[chosen]`에서 오류가 드러났다. 각 행의 후보 수가 w일 때 행 b의 선택 범위는 bw부터 (b+1)w−1까지다. 유효 후보가 없는 행도 마지막 후보를 읽고 결과를 버린다. 이번 설정의 최대 32행 × 32후보라 최대 인덱스는 1,023이다. 인덱스 수식의 정상 범위만으로 GPU 버퍼의 무결성을 확인할 수 없다.
- [8~17회 비교](../../logs/diagnostics/symmetric_xid31_2026-12-25_202235/iter8-17.csv)에서 평균 수집 시간은 51.52초에서 82.02초로, PPO 갱신은 2.87초에서 2.84초로 바뀌었다. 두 런 모두 이 구간의 과속 종료 비율은 100%였고 시드가 달랐다. 그래프를 꺼도 학습 중단은 발생했다. 이번 Xid 31만으로 Xid 32에 대한 효과는 판단할 수 없다.

이번 런은 18회 × 36스텝을 완료했다. 시드 5494로 처음부터 재현할 때는 예상 장애 구간 649~684스텝보다 이른 600스텝부터 [리셋 진단](../../src/contact_manipulation_symmetric/README.md#리셋-인덱스-오류-진단)을 켠다. 같은 시드라도 같은 시점에서 실패한다는 보장은 없다.

```bash
bash docs/training_stability_20261225/trace_training.sh --headless --num_envs 2048 --seed 5494 \
  env.reset_index_trace_from_step=600
```

새 런의 `robot_start_failure.json`은 로봇 초기화 구간을, `reset_index_failure.json`은 뒤이은 MDP 초기화를 추적한다. 동기화가 실패한 구간까지 좁히면 [Compute Sanitizer memcheck](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)로 해당 구간을 집중 검사할 수 있다. [NVIDIA의 Xid 31 설명](https://docs.nvidia.com/deploy/xid-errors/latest/analyzing-xid-catalog.html)은 애플리케이션, 드라이버, 하드웨어 가능성을 모두 포함한다.

### 드라이버 업데이트 후 19시 28분 Xid 32

18:21 KST 재부팅 시 [580.196.11이 로드됐다](../../logs/diagnostics/symmetric_xid32_2026-12-25_192820/host.txt). 커널은 6.8.0-163이다. 18:24 런과 17:18 런의 [환경 및 PPO 설정 차이](../../logs/diagnostics/symmetric_xid32_2026-12-25_192820/params.diff)는 시드와 로그 경로였다. 두 런 모두 `thumb_record`, 2,048환경, 추가 관성 0이다.

| 시각 KST | 관측 기록 |
|---|---|
| 19:28:16.786 | [TensorBoard](../../logs/diagnostics/symmetric_xid32_2026-12-25_192820/tb_summary.csv) iteration 244, 평균 에피소드 길이 164.11스텝, 과속 종료 비율 78.48%. 203개 태그의 스칼라 49,735개가 모두 유한했다. |
| 19:28:20 | [커널](../../logs/diagnostics/symmetric_xid32_2026-12-25_192820/kernel.log)의 학습 PID 5587에서 Xid 32, `intr 00200000`. [Kit](../../logs/diagnostics/symmetric_xid32_2026-12-25_192820/kit_error.log)의 첫 오류는 GPU Narrowphase 동기화 중 719였다. Kit 로그의 시각 정밀도는 초 단위다. |
| 19:28:22 이후 | [Kit 종료 시작](../../logs/diagnostics/symmetric_xid32_2026-12-25_192820/kit_close.log) 후 학습 프로세스 종료 확인. [사후 GPU 조회](../../logs/diagnostics/symmetric_xid32_2026-12-25_192820/gpu_after.txt)에서 복구 동작 요청 없음, 재전송과 열 제한 누적 시간은 0이었다. |

[CUDA 719](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html)는 커널 실행 실패다. 비동기 연산의 오류가 동기화에서 드러날 수 있어 물체 충돌 처리 자체를 원인으로 단정할 수 없다. 두 드라이버에서 Xid와 인터럽트 값이 같았다. 시드와 실행 조건이 달라 중단 시점 차이를 드라이버 효과로 해석하기 어렵다. GPU 장치 측 AER 오류는 0이었지만 상위 포트 00:03.1의 카운터와 장애 당시 전력·온도 추이는 확인되지 않았다.

진단 실험과 별개로 [model_200.pt](../../logs/rsl_rl/contact_manipulation_symmetric/2026-12-25_18-24-11/model_200.pt)에서 이어갈 수 있다. CPU에서 CRC, 532개 텐서 유한성, Actor·Critic 복원과 시험 입력, Adam 상태를 확인했다. 44회 업데이트는 저장되지 않았다. 아래 명령은 완료된 201회를 제외하고 총 90,000회와 시간 비용 시작 45,000회를 유지한다. 물리 상태와 난수열은 이어지지 않는다. 실제 재개는 하지 않았다.

```bash
bash docs/training_stability_20261225/trace_training.sh --headless --num_envs 2048 --seed 8831 \
  --resume --load_run 2026-12-25_18-24-11 --checkpoint model_200.pt \
  --max_iterations 89799 env.time_penalty_start_fraction=0.5011191661377076
```

### 새 커널에서 발생한 Xid 32

12월 25일 17:09 KST에 커널을 6.8.0-149에서 6.8.0-163으로 변경하고 드라이버 580.173.02를 유지했다. [학습 설정](../../logs/rsl_rl/contact_manipulation_symmetric/2026-12-25_17-18-29/params/env.yaml)은 `thumb_record`, 2,048환경, 시드 6862, UR5e 추가 관성 0, 과속 종료 활성이다.

| 시각 KST | 관측 기록 |
|---|---|
| 18:07:51 | [TensorBoard](../../logs/diagnostics/symmetric_xid32_2026-12-25/tb_summary.csv) iteration 148. 평균 에피소드 길이 133.21스텝, 과속 종료 비율 86.24%. 203개 태그의 스칼라 30,247개는 모두 유한했다. |
| 18:07:56.770 | [커널](../../logs/diagnostics/symmetric_xid32_2026-12-25/kernel.log)에 학습 PID 11470의 Xid 32, `intr 00200000`. 같은 채널에서 46 µs 간격으로 두 줄이 기록돼 한 사건으로 집계했다. |
| 18:07:57 | [Kit](../../logs/diagnostics/symmetric_xid32_2026-12-25/kit_error.log)의 첫 오류가 PhysX 내부 CUDA 719였다. 이후 CUDA 컨텍스트 및 [관절 속도 조회](../../logs/diagnostics/symmetric_xid32_2026-12-25/traceback.txt)가 실패했다. 학습 프로세스는 종료됐다. |

같은 RTX 3090에서 12월 5일 DiffIK와 14일 OSC에도 동일한 Xid 32와 인터럽트 값이 기록됐다. [NVIDIA Xid 분류](https://docs.nvidia.com/deploy/xid-errors/latest/analyzing-xid-catalog.html)에 따르면 PCIe를 통해 드라이버의 명령을 받는 DMA 컨트롤러가 문제를 보고했다. 오류 후 조회한 GPU PCIe 재전송 횟수와 [GPU 장치의 AER 카운터](../../logs/diagnostics/symmetric_xid32_2026-12-25/host.txt)는 모두 0이었다. 장애 순간 온도와 전력은 기록되지 않았다. 드라이버와 물리 연결의 영향을 분리하려면 추가 비교가 필요하다.

같은 설정으로 처음부터 재현하려면 현재 `thumb_record` 코드에서 다음 명령을 쓴다.

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/scripts/train.py --headless --num_envs 2048 --seed 6862
```

학습을 이어갈 때는 아래 명령을 쓴다. [model_100.pt](../../logs/rsl_rl/contact_manipulation_symmetric/2026-12-25_17-18-29/model_100.pt)의 ZIP CRC, 텐서 532개 유한성, Actor·Critic 복원과 Adam 상태를 CPU에서 확인했다. 체크포인트 이후 48회 업데이트는 저장되지 않았다. 물리 상태와 장면 난수열은 이어지지 않는다. [학습 스크립트](../../src/contact_manipulation_symmetric/scripts/train.py)는 0부터 붙인 번호 100을 완료된 rollout 101회로 해석한다. 남은 학습량은 89,899회이고 시간 비용은 기존 45,000회부터 적용되도록 개시 비율을 45,000 ÷ 89,899로 설정했다. 재개 명령은 실행하지 않았다.

```bash
./IsaacLab/isaaclab.sh -p src/contact_manipulation_symmetric/scripts/train.py --headless --num_envs 2048 --seed 6862 \
  --resume --load_run 2026-12-25_17-18-29 --checkpoint model_100.pt \
  --max_iterations 89899 env.time_penalty_start_fraction=0.5005617415099167
```

### 재부팅 전 12월 25일 새벽의 Xid 31

- `2026-12-24_23-35-01`의 [마지막 TensorBoard 기록](../../logs/diagnostics/symmetric_xid31_2026-12-25/tb_summary.csv)은 01:42:17, iteration 734였다. 01:42:24에 PID 810623의 Xid 31과 [PhysX 700](../../logs/diagnostics/symmetric_xid31_2026-12-25/kit_error.log)이 발생했다. 뒤이어 관절 속도 읽기가 실패했다. GPU 비동기 실행 때문에 이 조회가 최초 원인이라고 단정할 수 없다. 실패 직전 GPU 온도, 전력 및 메모리 사용량은 남아 있지 않다.
- Kit의 `kit_20261224_233450.log` 5320행에서 01:42:25에 `SimulationApp.close`가 시작됐으나 장면 종료 완료 로그가 없고 13:35:08까지 백그라운드 기록이 있다. 학습이 끝난 뒤 프로세스가 남아 있었던 정황이다. [CUDA 700](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html)은 같은 프로세스 안에서 학습을 계속할 수 없다. [학습 스크립트](../../src/contact_manipulation_symmetric/scripts/train.py)의 예외 처리 개선 시에는 최초 예외와 로그를 정리 작업 전에 디스크에 남긴다. 실패한 경우에만 종료 대기에 시간 제한을 두고 스택을 남기는 방안을 검토한다. 정상 실행의 느린 rollout에는 적용하지 않는다.
- `model_700.pt`는 CPU에서 CRC, 텐서 532개의 유한성, Actor·Critic 가중치 복원, Adam 상태를 확인했다. 이 검사는 실패한 rollout과 GPU 동작을 포함하지 않는다.

### CUDA 재설치 판단

RTX 3090 24 GiB, Ubuntu 22.04, 열린 커널 모듈과 사용자 드라이버 580.196.11, Isaac Sim 5.1, PyTorch 2.7.0+cu128이다. 현재 전력 상한 420 W는 해당 카드가 보고한 기본값이다. `nvcc`는 13.2이지만 별도 PyTorch 프로세스가 불러온 `libcudart.so.12`는 `env_isaaclab` 안의 CUDA 12.8 런타임이었다. 중단 당시 Kit 프로세스의 전체 라이브러리 목록은 없다. [CUDA 호환성 표](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)에서 580 계열은 12.x를 하위 호환한다. [Isaac Sim 5.1 요구 사항](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)의 Linux 검증 버전은 580.65.06이다. 버전 숫자 차이만으로 설치 손상을 의심할 근거가 약하다.

### 580.196.11과 Isaac Sim 및 Lab의 호환 범위

- [NVIDIA 580.196.11 Linux x86_64 지원 GPU](https://download.nvidia.com/XFree86/Linux-x86_64/580.196.11/README/supportedchips.html)에 RTX 3090(2204)이 있다. [Isaac Sim 5.1 요구 사항](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)은 Ubuntu 22.04를 포함하며 Linux x86_64에서 580.65.06으로 시험했다. 이 표의 최소 GPU는 RTX 4080이다. 드라이버의 3090 지원과 Sim의 GPU 검증 범위를 구분해야 한다.
- 이 컴퓨터의 Isaac Sim 5.1.0.0에 설치된 `isaacsim.app.compatibility_check` 1.1.1에서 `config/extension.toml`의 Linux 드라이버 최소값은 535.161이고 제외 구간은 비어 있다. 이 조건을 후보 버전 문자열에 적용하면 580.173.02와 580.196.11 모두 통과한다. 새 드라이버에서 PhysX GPU와 PPO가 244회까지 기록됐고 이후 오류가 발생했다.
- 로컬 Isaac Lab은 `v2.3.2-35-gd6a18c1fb4`다. [현재 체크아웃의 호환표](../../IsaacLab/README.md#isaac-sim-version-dependency)와 [v2.3.2 공식 호환표](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/README.md#isaac-sim-version-dependency)에 Sim 5.1이 포함된다.
- [Omniverse 검증 목록](https://docs.omniverse.nvidia.com/dev-guide/latest/common/technical-requirements.html)의 Linux GeForce R580 버전은 580.95.05다. 이 목록과 Sim 5.1의 시험 버전 모두 현재 드라이버와 후보보다 이전이다. [580.178.04 릴리스 노트](https://docs.nvidia.com/datacenter/tesla/tesla-release-notes-580-178-04/index.html)의 Xid 32 수정에는 큰 CUDA Graph와 `CUDA_SCALE_LAUNCH_QUEUES` 2x·4x 조건이 붙는다. 실패 당시 이 조건에 해당했다는 기록은 확인되지 않았다.

### 다음 로컬 진단 순서

1. 가능하다면 동일한 RTX 3090을 정상 본체에서, 동급의 정상 카드를 로컬 본체에서 각각 비교한다. 같은 드라이버와 시드 8831, 원래 학습 설정을 사용한다. 오류가 카드를 따라가는지 본체에 남는지 구분하기 위한 시험이다. 부팅 시 로컬은 이미 PCIe Gen3 ×16으로 연결됐다.
2. 19:28 중단 이후 상태 전이, 지지 판정, 초기 로봇 자세 계산에 쓰는 CUDA Graph를 기본으로 껐다. 12월 5일·14일과 25일 두 차례의 Xid 32에서 세 항목이 모두 켜져 있었다. 정상 런에서도 사용하는 설정이므로 원인으로 확정할 수 없다. 모델 컴파일과 PhysX GPU는 유지한다. 아래는 직전 시드로 처음부터 시작하는 진단 명령이다. 위의 재개 명령도 현재 기본값을 따른다.

```bash
bash docs/training_stability_20261225/trace_training.sh --headless --num_envs 2048 --seed 8831
```

[진단 스크립트](trace_training.sh)는 학습 인자를 그대로 전달한다. `logs/diagnostics/training_*`에 2초 간격 전력, 클록, GPU 온도, 메모리 사용량, PCIe 연결 상태와 누적 제한 시간, 시작·종료 시점 재전송 및 AER 카운터, 종료 코드와 커널·표준 오류를 기록한다. 이 카드에서 조회할 수 없는 메모리 온도와 짧은 전력 변동은 확인하기 어렵다. 실제 GPU에서 `--check`를 실행했고 모의 실패 프로세스에서 종료 코드 전달과 모니터 정리를 확인했다.

3. 한 번 244회를 넘기는 것으로 판단하지 않고 반복 실행으로 GPU 가동 시간과 완료한 rollout 수를 함께 비교한다. 그래프 비활성화로 부하와 연산 순서도 달라질 수 있다. Xid 32가 재발하면 이 세 그래프가 없어도 오류가 발생한다는 뜻이다. 직전의 그래프 활성 조건을 재현하려면 명령 끝에 `env.transition_cuda_graph=true env.support_cuda_graph=true env.robot_start_cuda_graph=true`를 추가한다.

4. 재발하면 재부팅 전에 `journalctl -k -b -o short-iso --grep='NVRM: Xid|AER:|oom-kill|Out of memory'`와 [NVIDIA 진단 보고서](https://docs.nvidia.com/deploy/xid-errors/latest/working-with-xid-errors.html)를 보관한다. `sudo nvidia-bug-report.sh`의 결과는 시스템 정보가 포함되므로 외부 공유 전에 검토한다.
   - Xid 32가 재발하거나 다른 앱에서도 오류가 난다면 동일한 테스트를 카드와 본체를 바꿔 비교한다. 오류가 카드를 따라가면 GPU와 VRAM, 본체에 남으면 전원 공급과 PCIe 연결 및 슬롯을 우선 점검한다. 고부하 상태의 전력 공급과 발열도 함께 본다.
   - 같은 학습 구간에서 Xid 31 또는 인덱스 오류가 반복되면 현재 드라이버를 고정한다. 이전 그래프 활성 조건을 기준으로 환경 그래프만 끈 현재 기본값과, 그래프를 켠 채 `agent.actor.compile_model=false agent.critic.compile_model=false`로 모델 컴파일만 끈 조건을 따로 비교한다. 모델 컴파일 및 환경 그래프를 꺼도 Triton, Warp, PhysX 연산은 실행된다.
   - 짧게 재현 가능할 때는 [동기 실행](https://docs.pytorch.org/docs/stable/cuda_environment_variables.html)을 위해 `CUDA_LAUNCH_BLOCKING=1 HYDRA_FULL_ERROR=1`을 명령 앞에 붙이고, 축소된 재현 사례에 [Compute Sanitizer memcheck](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)를 적용한다. 12/22의 인덱스 오류는 해당 런의 시드와 설정으로 [부분 리셋 추적](../../src/contact_manipulation_symmetric/README.md#리셋-인덱스-오류-진단)을 별도 적용한다.
   - 라이브러리 혼용을 의심할 구체적 증거가 생기면 현재 환경을 보존한 채 동일한 Isaac Sim 및 PyTorch 버전의 깨끗한 환경과 비교한다. 설치된 다른 패키지의 의존성 경고가 있으므로 기존 환경에서 무작정 PyTorch를 업그레이드하지 않는다.

## 2. 엄지를 사용하며 반복하는 이유와 다음 보상 실험

**제안은 에피소드별로 새로 확보한 면적과 새로 단축한 거리만 보상하는 것이다.** 두 방향 중 어느 쪽을 택해도 같은 기록을 쓴다. 감싸기와 방향 선택을 학습할 기회는 남기고, 한 번 통과한 구간을 다시 지나며 같은 점수를 쌓는 구조를 바꾸는 실험이다. 아직 학습 코드에는 적용하지 않았다.

### 실제 궤적에서 나타난 문제

기존 Base `2026-12-23_03-23-51`의 [공통 256장면](../training_comparison_20261223/base_first_exit_20261225.csv)에서 17,600회 정책은 중심 이탈 후 0.2초 이내에 돌아온 90개 중 84개에서 게이트를 계속 유지했다. 가까운 쪽이 막힌 111개 중 중심이 이탈한 42개 모두 열린 쪽으로 나갔지만, 41개는 완전히 빠져나오기 전 돌아왔다. 이들 중 39개는 돌아오는 동안 게이트가 끊기지 않았다. 이 결과는 엄지 접촉과 방향 선택이 가능해진 뒤에도 반복이 유리할 수 있음을 보여준다. 반복을 위해 의도적으로 물체를 들었다는 증거는 없다.

[현재 보상](../../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/rewards.py)에서 겹침이 줄고 다시 증가한 뒤 같은 폭만큼 줄면 양의 개선량을 두 번 더한다. 가까운 초기 빈 영역까지 거리도 같은 계산을 한다. 중심이 한 번도 나가지 않으면 `thumb_reentry`의 비용은 0이다. [기존 1,280개 궤적](../reentry_20261224/per_scene.csv)에서 두 항을 분해해 보면 Clearance 35,073.88점 중 33,784.69점(96.32%), Relocation 32,249.58점 중 29,335.31점(90.96%)이 해당 시점까지의 최고 기록을 넘지 못한 부분이었다. 이 비율에는 정상적인 재파지와 우회, 과거 게이트가 꺼져 보상을 받지 못했던 구간의 회복도 포함된다. 반복이 발생한 장면의 비율로 해석하지 않는다.

#### 경계 안에서만 움직여도 보상이 쌓인 사례

17,600회, seed 2887, 환경 ID 50의 Sugar Box는 400스텝 동안 중심이 경계 안쪽에 최소 6.84 mm 남았다. XY 누적 이동 3,270 mm, 순변위 201 mm, 기록된 성공 0회였다. 진행 보상은 Clearance 164.95, Relocation 169.16이었다. −7.5 재진입 비용은 0이다. 최고 기록 기준으로는 합계 2.07점이 남는다. 중심이 나가지 않은 600개 장면 중 기존 진행 보상이 가장 높은 사례를 골랐다. 전형적인 장면을 나타내지는 않는다.

![중심의 경계까지 거리와 두 방식의 누적 진행 보상](sugar_box.png)

[벡터 PDF](sugar_box.pdf) · [PNG 원본](sugar_box.png) · [400스텝 시계열과 초기값](sugar_box.csv) · [그림 재생성](plot_example.py)

윗선이 0에 닿으면 물체 중심이 경계에 도달한다. 7.86초에 가장 가까웠지만 여전히 6.84 mm 안쪽이었다. 아래 두 선은 같은 궤적의 누적 진행 보상이다. 3.54초부터 8초까지 기존 점수는 58.86에서 334.11로 275.25점 증가했다. 같은 구간에서 최고 기록만 인정하면 2.07로 일정하다. 경계까지의 거리는 재진입 여부를 설명하며, 실제 진행 보상은 면적과 빈 영역까지의 거리로 정해진다.

#### 3.54~3.90초의 한 번의 왕복

![경계 안에서 한 번 왕복한 구간](sugar_box_cycle.png)

19개 표본 모두 엄지 게이트가 켜져 있었고 접촉 패드는 9~12개였다. XY 누적 이동은 188.40 mm, 시작점과 끝점 간 거리는 2.16 mm였다. Access region과의 겹침 면적은 6,871 → 14,177 → 7,245 mm²로 끝에서 오히려 늘었다. 기존 방식은 회복 구간에도 보상을 주므로 Clearance 12.923점과 Relocation 11.204점이 추가됐다. 최고 기록 기준의 추가 보상은 두 항 모두 0이다. [확대 그림 재생성](plot_sugar_box_cycle.py)에는 같은 디렉터리의 CSV와 나눔바른고딕 글꼴을 쓴다.

### 관련 근거와 적용 범위

- [NVIDIA IsaacGymEnvs Allegro-Kuka](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/tasks/allegro_kuka/allegro_kuka_base.py#L725-L738)는 물체의 키포인트 중 목표에서 가장 먼 점의 거리를 추적한다. 과거 최솟값보다 개선된 양에만 들기 조건을 곱한다. [DexPBT 식 (2), (4)](https://arxiv.org/pdf/2305.12127#page=4)도 한 번의 시도에서 달성한 최솟값을 기준으로 접근과 목표 도달을 보상한다. 여기서는 두 항의 진행도를 각각 추적하고 기존 엄지 게이트를 쓴다.
- [Unity ML-Agents #631](https://github.com/Unity-Technologies/ml-agents/issues/631#issuecomment-381439220)은 접근 시 양수만 지급할 때 왕복으로 보상을 얻을 수 있다고 지적한다. [#944](https://github.com/Unity-Technologies/ml-agents/issues/944#issuecomment-401759383)에서는 조금만 전진해도 고정 점수를 주자 느린 전진이 유리해졌다. 두 이슈는 사례와 가설을 제공한다. 이 과제에서는 기록 갱신 횟수 대신 갱신 폭을 쓴다.
- [APEX III-A2](https://arxiv.org/html/2602.11143v3#S3.SS1.SSS2)는 반복 통과를 막기 위해 과거 최고 진척을 추적한다. 해당 연구는 기록 갱신 여부를 이진 보상에 활용한다. 여기서는 기존 진행량의 단위와 크기를 보존한다. 기록을 쓰면 동일한 현재 상태의 가치가 이력에 따라 달라진다. [Allegro-Kuka의 관측 구현](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/tasks/allegro_kuka/allegro_kuka_base.py#L1022-L1028)은 최근접 기록도 관측에 포함한다. 우리 실험 1차에서는 관측을 유지한다. 초기 비전으로 복원할 수 없는 정답 기하를 Actor에 추가하면 비교 조건이 달라진다.

### 기록 갱신과 후퇴 감점의 차이

[DexPBT 식 (4)](https://arxiv.org/pdf/2305.12127#page=5)는 새로 가까워진 거리에 대한 보상과 목표에 도달했을 때의 성공 보상을 분리한다. [Allegro-Kuka 코드](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/tasks/allegro_kuka/allegro_kuka_base.py#L766-L788)는 목표 오차 허용 범위에 든 스텝을 누적하고 성공 보너스를 나누어 지급한다. 연속 유지 여부는 별도로 판단해야 한다. 이 두 출처는 같은 계열의 설계다.

[Learning Holistic Whole-Body Loco-Manipulation 식 (12)](https://arxiv.org/html/2609.18930v1#S3.SS3)는 위치와 회전의 최소 오차를 한 명령 동안 각각 저장한다. 이를 참고해 이 과제의 면적과 거리 기록을 분리했다. 해당 연구의 지수 가중과 위치·회전 비율은 가져오지 않았다. [APEX 식 (1)~(2)](https://arxiv.org/html/2602.11143v3#S3.SS1.SSS2)는 기록을 넘으면 0, 그 외에는 −1을 주고 이력을 Critic에 제공한다. 여기서는 초기 접촉을 준비하는 동안 비용이 누적되는 위험 때문에 기록 비교만 적용하는 방안을 제안한다.

[OpenAI Dactyl 4.2절](https://arxiv.org/pdf/1808.00177#page=6)은 목표 회전 오차의 감소와 증가를 모두 반영한다. 이 원리만 빌려 우리 두 항에서 후퇴도 차감하면, 위 3.54~3.90초의 18개 전이에서 아래 결과가 나온다. 실제로 9~12개 패드가 접촉했고 게이트는 항상 켜져 있었다. 거리 변화는 클리핑 한계 이내였다. 고정 10개는 배율이 달라지는 영향만 분리하기 위한 가상 비교다.

| [같은 왕복의 재채점](sugar_box_cycle_rewards.csv) | 두 항의 단순합 | 3.54초부터 γ=0.95 할인합 |
|---|---:|---:|
| 기존 양의 개선량 | +24.13 | +11.99 |
| 후퇴도 차감, 실제 패드 수 | +2.61 | −5.68 |
| 후퇴도 차감, 배율 10 고정 | −0.59 | −7.10 |
| 과거 최고 기록 갱신량 | 0 | 0 |

거리와 겹침이 모두 약간 악화돼 고정 배율의 단순합은 음수다. 실제로는 돌아오는 구간에서 패드 수가 늘어 단순합이 양수가 된다. 이 구간은 후퇴가 먼저라 할인합은 음수다. 이 값은 구간 시작점에 따라 달라지며 PPO의 advantage 또는 전체 에피소드 수익을 뜻하지 않는다.

### 제안식

`C_t`는 초기 겹침 대비 현재의 signed Clearance, `d_t`는 Blocker 중심에서 리셋 때 정한 재배치 구역들의 합집합까지 최단 평면 거리(m)다. 현재 설정과 같이 전면 통로를 포함한다. `g_t`는 직전과 현재 모두 엄지 패드 한 개 이상, 다른 손가락 패드 한 개 이상, Enclosure 0.30 이상일 때 1이다. `n_t`는 현재 Blocker에 닿은 패드 수다. 아래 식은 제어 간격 0.02초를 반영한 실제 스텝 보상이다.

$$
 C^*_{t-1}=\max_{0\le k<t}C_k,\qquad d^*_{t-1}=\min_{0\le k<t}d_k
$$

$$
 R_t=g_t n_t\left(0.60[C_t-C^*_{t-1}]_+
 +0.84\,\mathrm{clip}\left(\frac{d^*_{t-1}-d_t}{0.08},0,1\right)\right).
$$

가중치는 30과 42, 참조 속도는 4 m/s다. 실제 RewardManager는 dt를 곱하므로 함수 안에서 0.02를 다시 곱하지 않는다. 예를 들어 Clearance가 0 → 0.6 → 0.3 → 0.6 → 0.8로 변하면 기존의 양의 개선량 합은 1.1, 새 기준은 0.8이다. 후퇴할 때 감점하지 않고 0.6을 다시 지나도 가산하지 않는다.

- 리셋 시 해당 환경의 `C*=0`, `d*=초기 거리`로 시작한다. 이전 기록과 비교한 뒤 유효한 물리 샘플마다 갱신한다. 잘못된 샘플은 지급·갱신에서 제외한다. 양쪽의 거리 중 최솟값을 공유하고 게이트 해제, 방향 전환, 접촉 상실, rollout 경계에서는 초기화하지 않는다. 새 배치에서만 초기화한다.
- 상한을 관리하는 값은 접촉 수가 곱해지기 전의 기하량이다. 정지 상태에서 접촉 수만 바뀌어도 진행 보상이 발생하지 않는다. 접촉이 끊겼을 때도 기록을 갱신하므로 재파지 시 과거 이동을 소급 지급하지 않는다. 반대로 물체가 순간적으로 튀어 기록이 너무 빨리 소진될 위험은 있다.
- 기존 양의 함수를 유지하려면 같은 스텝에 `기존 진행 보상 − 제안식`만 별도로 차감할 수 있다. 계산상 순진행 보상은 제안식과 동일하며 음수가 되지 않는다. 이번 비교에서는 기존 −7.5를 중복 부과하지 않는다. 새 기록 방식은 실질적인 양의 진행 보상 규칙을 바꾸므로 기존 `thumb`과 `thumb_reentry`를 유지한 별도 모드로 시험한다.
- 기존 비용을 키우면 손을 놓은 뒤에도 물체가 안쪽으로 밀리는 순간 손실을 받는다. 반면 제안식은 그 순간 비용이 없고 같은 구간을 회복할 때 추가 점수가 없다. 감점 시점이 달라지므로 PPO의 할인율 0.95에서 두 방식은 총합이 비슷해도 차이가 난다.

### 좌우 목표가 함께 있을 때의 재지급 검사

[현행 거리 함수](../../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/rewards.py#L599-L640)는 리셋 때 정한 모든 유효 구역과 전면 통로까지의 XY 거리 중 가장 작은 값 하나를 환경마다 반환한다. 현행 양의 진행 보상은 이 값이 직전 스텝보다 줄 때마다 켜진다. 제안식은 매 스텝 구역 전체에서 최솟값을 먼저 구하고, 그 값의 시간상 최솟값 하나를 리셋까지 유지한다.

시작 거리를 100 mm로 두고 왼쪽에서 20 mm까지 접근했다면, 중앙으로 돌아와 오른쪽 20 mm에 도달할 때까지 추가 지급은 없다. 이후 오른쪽 10 mm에 도달하면 새로 단축한 10 mm만 지급 대상이다. 할인·게이트·패드 수·클리핑을 적용하기 전 에피소드 전체에서 인정된 거리의 합은 최초 거리에서 역대 최단 거리를 뺀 값이다. 구역별 기록을 따로 두면 이 성질이 깨진다. 중심이 전면 통로에 닿는 순간에도 최단 거리는 0이 되므로 완전 이탈이나 안착은 따로 판정해야 한다.

[CPU 검사](check_side_switch.py)에서 [대칭 배치 구간별 비교](side_switch.csv)는 10 mm씩 이동하고 게이트가 열린 채 패드 5개를 유지한 경우다. 추가로 기존 Base 17,600회 1,280개 배치 중 좌우에 목표 구역이 있는 474개를 복원했다. 각 배치에서 ‘초기 중심 → 첫 목표 중심 → 초기 중심 → 반대 목표 중심’ 경로를 두 순서로 만들었다. 현행 방식은 두 번째 접근에서 948/948회 양의 Relocation을 지급했고, 제안 방식은 0/948회였다. 실제 정책이 방향을 바꾼 빈도나 충돌 없는 경로의 수를 측정한 결과가 아니다. 저장소 루트에서 `CUDA_VISIBLE_DEVICES="" python docs/training_stability_20261225/check_side_switch.py`로 재현한다.

### 고정된 행동에 대한 재채점

[집계표](summary.csv) · [장면별 1,536행](per_episode.csv) · [재계산 코드](compare_progress.py)

각 행의 비율은 그 집단에서 원래 받은 두 진행 보상 총합을 100%로 놓고 계산했다. −7.5 열은 해당 비용만 빼고, 나머지 대안은 이 비용 없이 각각 계산했다. 17,600회 전체에 공통 256개가 포함된다. `success`는 기록상 한 번이라도 환경 성공 조건을 만족했다는 뜻이다.

| 집단 | 원래 진행 보상 합계 | −7.5 차감 후 | 첫 중심 재진입부터 기록 적용 | 리셋부터 기록 적용 | 게이트 유효 시에만 기록 |
|---|---:|---:|---:|---:|---:|
| 3,950회 공통 256개 | 533.34 | 92.64% | 97.81% | 72.16% | 72.22% |
| 위 정책에서 성공한 41개 | 170.83 | 94.21% | 99.84% | 78.51% | 78.63% |
| 17,600회 공통 256개 | 12,760.90 | 14.59% | 12.82% | 6.55% | 6.58% |
| 17,600회 전체 1,280개 | 67,323.46 | 10.17% | 10.44% | 6.24% | 6.28% |

첫 재진입부터 적용하는 대안도 최고 기록은 리셋부터 추적한다. 첫 재진입 전까지는 기존 점수를 그대로 둔다. 게이트 유효 시에만 기록하는 대안은 유효 구간 끝점만 이력에 반영하고 지급액을 그 스텝의 개선량으로 제한한다.

**판단 근거**

1. 첫 재진입 이후 60,550.28점 중 최고 기록을 갱신한 분량은 253.28점(0.42%)이었다. 17,600회의 1,280개 중 638개가 재진입했고 603개가 2회 이상 재진입했다. 288개는 −7.5 비용이 두 진행 보상의 합을 초과했다. 이 수치는 전체 에피소드 수익이 음수라는 의미를 갖지 않는다.
2. 첫 재진입부터만 적용하면 3,950회에서 초기 조작 보상 대부분을 지킨다. 그러나 위 Sugar Box와 같이 경계 안에서 반복하는 전략이 남는다. 두 항 모두 처음부터 기록하는 실험을 먼저 권한다. 게이트가 유효할 때만 기록하더라도 차이는 작았다.
3. 3,950회에서 한 번이라도 양의 진행 보상을 받는 장면은 111개에서 107개로 줄고, 전체 지급액은 27.84% 감소한다. 정상적인 우회와 재파지 과정에서 회복하는 구간에도 영향을 준다. 3,950회는 학습 첫 수백 회를 대표하지 않는다. 4,000회 전후에 엄지 게이트 충족률, 첫 진행 보상 수령률, 첫 이탈에서 완전 이탈까지 이어진 비율을 기존 `thumb`과 비교한다.
4. 이후에는 성공 경험과 종료 시 성공을 구분하고, 최초 완전 이탈 후 관측이 남은 장면의 1초 유지율과 재진입 횟수를 본다. 중심 미이탈 장면의 XY 누적 이동거리와 순변위도 함께 본다. 점수가 사라져도 Contact hold와 Enclosure를 계속 받으면서 가만히 잡고 있을 수 있다. 실제 반복 감소와 목표 달성은 재학습으로 검증한다. 최초 성공 보너스나 유지 보상은 이번 변수에서 분리한다.

이번 계산에는 다른 보상, PPO 할인 및 정책 변경 효과가 없다. 시드 2886·2887의 256개는 두 체크포인트의 초기 관측과 시작점, 경계, 물체 종류를 대조했다. 2888·2889의 1,024개는 17,600회에만 존재한다. 첫 에피소드 종료 스텝까지 포함했다. 초기 배치를 복원해 활성 ID, Blocker와 배치 경로를 검증하고, [기존 재진입 분석](../reentry_20261224/replay.py)의 재산출 결과와 대조한다.

### 재현

저장소 루트에서 `env_isaaclab`을 활성화하고 진행한다. 재채점에는 로컬 `test_logs` 아래의 기존 Base 배치와 궤적이 필요하다. 그림은 이 디렉터리의 시계열만 있어도 생성 가능하다.

```bash
CUDA_VISIBLE_DEVICES="" python docs/training_stability_20261225/compare_progress.py
python docs/training_stability_20261225/plot_example.py
```
