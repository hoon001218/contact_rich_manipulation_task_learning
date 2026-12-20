# 손가락 안쪽 접촉을 유지한 채 재배치하는 경우의 보상

[장면별 결과](inner_digit_scenes.csv) · [집계](inner_digit_summary.csv) · [재채점 코드](inner_digit_bonus.py) · [관측 검토](observable_wrap.md)

## 참고한 설계

[Frau-Alfaro 등, Learning Dexterous Object Handover, 그림 4와 식 6](https://arxiv.org/pdf/2506.16822#page=4)은 조작할 물체와 각 마디의 이진 접촉에 부위별 가중치를 적용한다. [공개 설정](https://github.com/AUROVA-LAB/aurova_reinforcement_learning/blob/2aa02ee10ceb6774c3d6380862ecfcd68a635ed9/bimanual_handover/bimanual_direct_env_cfg.py#L517-L553)에서 세 손가락은 안쪽 마디 각각 0.65, 손끝 0.40이다. 엄지는 별도 구성이다. [정책 입력](https://github.com/AUROVA-LAB/aurova_reinforcement_learning/blob/2aa02ee10ceb6774c3d6380862ecfcd68a635ed9/bimanual_handover/bimanual_direct_env.py#L523-L551)과 [접촉 가중합](https://github.com/AUROVA-LAB/aurova_reinforcement_learning/blob/2aa02ee10ceb6774c3d6380862ecfcd68a635ed9/bimanual_handover/bimanual_direct_env.py#L639-L656)은 서로 다른 정보를 쓴다. 부위 가중치만 별도로 검증한 결과는 아니다.

[Isaac Lab Cabinet](../../IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/cabinet/mdp/rewards.py#L137-L147)은 두 손끝 사이에 손잡이가 있으면 서랍 열림 위치 보상을 두 배로 준다. [DexPoint 식 2~3](https://proceedings.mlr.press/v205/qin23a/qin23a.pdf#page=4)은 엄지를 포함한 다중 접촉을 들어 올리기 보상에 곱한다. 우리 과제에서는 큰 물체의 일부만 지지해도 되므로 기본 진행 보상을 그대로 유지한다.

## 첫 실험 제안

기존 두 진행 항은 각각 현재 Blocker 접촉 패드 수 n에 비례한다. 같은 안쪽 패드로 20 ms 간격 두 시점에 모두 Blocker에 닿은 손가락 수를 h로 두고 진행 항에만 n + 0.5h를 사용한다. 검지~소지는 각 1·2번, 엄지는 1·2·3번이 안쪽 패드다. 한 손가락에 여러 안쪽 패드가 닿아도 h에는 한 번만 더한다. 손끝과 손바닥은 기존 n에만 포함한다. reset 직후에는 이전 접촉을 모두 지운다. 0.5는 시험 계수다. 서로 다른 세 손가락의 안쪽으로 같은 진전을 내면 4.5개 패드에 해당해 손끝 네 개의 4를 넘는다. 계수 1/3에서 두 경우가 같다.

정책은 현재와 직전 촉각으로 유지된 부위를 관측할 수 있고 학습 보상에서는 Blocker만 필터링한다. 같은 손가락의 안쪽 패드를 유지한 채 실제로 재배치한 이득을 학습하는 것이 목적이다. 자세 형성 동안은 기존 거리·정렬·접촉 유지가 남는다. 접촉 초기부터 진전이 거의 없으면 추가 신호가 드물 수 있다. 마디 접촉은 굽힘이나 안정적인 파지의 보증이 아니며, 자세를 편 채 옆면에 댄 경우도 점수를 받을 수 있다.

## 과거 녹화로 비교

2026-11-19 model_88700의 최초 Blocker 접촉부터 10개 제어 표본을 확보한 187장면 중 [기존 비교](README.md)의 초기 겹침 면적 비율 0.9~1.1 검사를 통과한 180장면이다. 서버 D의 Clearance 30, Relocation 30, Contact hold 3을 기준으로 했다. 로컬 E의 Relocation 42와 구별한다. 촉각과 보상을 저장된 궤적에서 읽고 두 방식의 추가 지급액을 비교했다. 별도 학습은 수행하지 않았다.

| 대안 | 양수인 장면 | 양수인 시점 | 추가분 합계 | 같은 시도에서 최초 확보한 111장면의 추가분 점유율 |
|---|---:|---:|---:|---:|
| 유지한 손가락마다 스텝당 1.5 × 0.02 추가 | 103 | 764 | 75.48 | 76.59% |
| 진행 보상에 손가락마다 0.5개 패드 상당 추가 | 101 | 588 | 74.64 | 88.42% |

진행에 추가할 때는 기존 두 항의 합에 0.5h/n을 곱해 추가분을 구했다. n이 0이면 추가분도 0이다. 유지에만 추가하면 16.47점(21.82%)을 두 진행 항이 모두 0인 시점에도 지급한다. 진전 없는 접촉도 준비 동작일 수 있다. 진행에 추가점을 받은 101장면 중 70개는 안쪽 접촉 유지가 처음 확인된 즉시, 31개는 20~140 ms 뒤에 처음 받았다. 접촉 100 ms 전 네 손가락의 명령이 모두 굽힘이었던 91장면 중 88개, 모두 폄이었던 84장면 중 9개에서 진행 추가분이 양수였다. 같은 배치에서 굽힘만 바꾼 실험은 아니다.

기존 진행 합은 263.44에서 338.08로 28.3% 커진다. 주변 물체별 최대 변위를 각각 10 mm 미만으로 유지하며 같은 시도에 확보한 33장면의 진행 보상 점유율은 21.56%에서 21.78%로 바뀐다. 첫 200 ms에 주변 물체 하나라도 50 mm 이상 이동한 장면의 점유율은 20.00%에서 20.27%로 바뀐다. 이 설계가 주변을 더 보존한다는 근거는 없다.

비교군은 서버 D 원본, 실험군은 D에서 진행 계수만 변경한다. 총액 증가와 접촉 형태의 영향을 구분하려면 과거 표본의 전체 합을 맞춘 추가 대조군으로 n을 유지하고 두 진행 weight만 약 38.5로 올린다. 이 값이 새 학습의 평균 보상까지 맞춘다는 보장은 없다. 같은 평가 배치에서 미접촉·조기 종료를 포함해 안쪽 접촉을 유지한 상태의 순진전, 주변 최대 변위, 주변을 보존한 유효 확보율, 과속 종료율을 비교한다.

재계산은 원본 녹화, wrap_scenes.csv 및 12월 18일의 grasp_avoidance.csv가 필요하다.

~~~bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" python -B docs/training_comparison_20261220/inner_digit_bonus.py
~~~
