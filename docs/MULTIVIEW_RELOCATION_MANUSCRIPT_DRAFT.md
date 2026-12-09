# 밀집 선반의 Blocker 재배치 실험

## 평가 설정

밀집 선반에서 학습한 정책이 Target을 가리는 Blocker를 옮겨, 선반 정면에서 Target까지의 접근 영역을 확보할 수 있는지 평가하였다. 평가 대상은 학습 체크포인트 `model_88700.pt`이다. 한 Scene의 관측 시간은 50 Hz에서 400스텝인 8초였다. Scene 내 리셋은 동일한 초기 배치에 대한 재시도로 간주하였으며, 유효한 재배치가 한 번 이상 이루어지면 해당 Scene을 성공으로 판정하였다. 유효 재배치는 Blocker의 평면 투영 외곽이 접근 영역에서 완전히 벗어나 선반 안에 있고, 도착까지 Target과 선반의 변위·회전 및 주변 물체의 초기 점유 영역 유지 조건을 만족한 경우이다. 평가에는 완전하게 녹화된 330개 Scene을 사용하였다. 접촉 전 수직 낙하가 반복된 5개 Scene과 첫 확보 전에 주변 물체 간 관통이 확인된 1개 Scene을 제외하여 324개를 집계하였다. [성공·제외 기준](MULTIVIEW_RELOCATION_EVALUATION.md) · [Scene별 판정][official]

## 실험 결과

정책은 **324개 Scene 중 210개(64.81%)**에서 접근 영역을 유효하게 확보하였다. 첫 확보까지의 시간 중앙값은 1.31초, 90백분위는 4.34초였다. 실패 114개 중 104개에서도 유효한 겹침 감소가 관측되었으며, 16개는 초기 겹침의 90% 이상을 제거하였다. 실패의 양상을 파악하기 위해 손의 접근, tactile 접촉 형성, 접촉 이후 물체 이동을 순서대로 비교하였다. [Scene별 판정][scene-csv]

### 접근에서 조작까지 성공과 실패가 갈리는 시점

모든 Scene에서 적어도 한 패드의 중심이 Blocker OBB로부터 15 mm 이내에 들어오거나 Blocker tactile이 검출되었다. 시작 후 1초 이내 이 접근 기준을 충족한 비율은 이후 성공 Scene의 **197/210(93.8%)**, 실패 Scene의 **74/114(64.9%)**였다. 같은 시간 안에 접근한 장면으로 제한해도 tactile이 검출된 비율은 이후 성공군 **140/197(71.1%)**, 실패군 **37/74(50.0%)**였다. 최초 확보를 만든 에피소드에서는 성공 210개 모두에서 Blocker 접촉이 검출됐으며, 양의 겹침 감소량 중 두 프레임에 연속으로 tactile이 검출된 구간의 비중은 Scene별 평균 92.5%였다. [단계별 집계][stage-data] · [접촉 중 겹침 감소량 집계][conditions]

실패 114개는 세 가지로 나뉘었다. 48개에서는 유효 구간에 Blocker tactile이 검출되지 않았다. 37개에서는 접촉이 검출됐으나 같은 에피소드에서 초기 겹침의 절반을 제거하지 못했다. 이 중 30개에서는 Blocker 중심이 첫 접촉 위치에서 20 mm 이상 이동했다. 나머지 29개는 접촉 뒤 초기 겹침의 절반 이상을 제거했고 접근 영역 완전 확보에는 이르지 못했다. 따라서 전체 실패에는 접촉 형성의 문제, 물체를 움직였어도 충분한 면적을 확보하지 못한 경우, 경계 통과를 끝내지 못한 경우가 모두 포함된다. 여기서 미검출은 센서로 확인된 접촉이 없었다는 뜻이며 손등 등 센서가 없는 표면의 접촉은 기록으로 식별할 수 없다. [Scene별 단계 기록][stage-scenes]

접촉 이후에는 각 Scene의 첫 유효 tactile 검출 시점부터 같은 에피소드의 0.20초를 비교하였다. 최초 접촉을 만들었던 에피소드와 최종 성공 에피소드는 다를 수 있다. 해당 구간을 유효하게 관측했고 창 안에 이미 성공하지 않은 187개에서, Blocker가 이동한 누적 거리 중앙값은 이후 성공 135개에서 42.0 mm, 실패 52개에서 26.4 mm였다. 겹침 제거율 변화는 전체 비교에서 **+5.2%p 대 −10.9%p**였으나, 초기 경계 방향별로는 다른 양상이 나타났다.

| 초기에 가까운 Access 경계 | 이후 결과 | Scene | 겹침 제거율 변화 (중앙값) | 측면 순변위 (중앙값) |
|---|---|---:|---:|---:|
| 왼쪽 | 성공 | 69 | +48.8%p | 왼쪽 13.8 mm |
| 왼쪽 | 실패 | 14 | +14.5%p | 왼쪽 5.3 mm |
| 오른쪽 | 성공 | 66 | −36.7%p | 왼쪽 50.1 mm |
| 오른쪽 | 실패 | 38 | −16.5%p | 왼쪽 5.7 mm |

오른쪽 경계가 가까웠던 Scene에서는 이후 성공군이 초기에 겹침을 더 크게 늘리면서 왼쪽으로 더 많이 이동했다. 이 궤적은 Blocker가 가까운 오른쪽 경계에서 멀어져 접근 영역을 가로지른 뒤 왼쪽으로 빠져나가는 움직임과 일치한다. 첫 0.20초의 겹침 변화는 초기 배치와 이동 방향을 함께 볼 때 의미를 갖는다. 이 비교에서는 창 안에 성공한 49개, 리셋이나 관측 종료로 창을 완성하지 못한 40개, 접촉 미검출 48개가 제외됐다. [경계별 초기 조작 기록][stage-data]

![성공과 실패의 단계별 비교 및 첫 접촉 직후 이동 방향][stage-plot]

**그림 1. 접근·접촉·조작 단계의 비교.** (a) 최초 유효 확보까지 또는 실패 Scene의 유효 기록에서 각 지표가 관측된 비율. (b–c) 첫 tactile 전 프레임 대비 0.20초의 겹침 제거율 변화와 측면 순변위. 음의 순변위는 왼쪽 이동을 뜻한다. 작은 점은 Scene, 굵은 선과 큰 점은 사분위 범위와 중앙값이다. [벡터 PDF][stage-pdf]

### 접촉 개수 및 유지 시간과 성공률

성공 Scene에서 접촉이 많이 보였다는 결과에는 성공 전까지의 관측 시간과 진행 상태가 함께 반영된다. 같은 시간에 비교하기 위해 Scene 시작 1초 시점에 아직 성공하지 않은 283개를 남기고, 첫 1초 구간의 접촉과 이후 성공의 관계를 측정하였다. 동시 접촉의 최댓값이 **0개, 1–2개, 3–4개, 5개 이상**일 때 이후 성공률은 각각 **47.6%(70/147), 63.2%(36/57), 66.7%(10/15), 82.8%(53/64)**였다. 처음에 왼쪽 경계가 가까웠던 장면에서 1–2개와 5개 이상은 각각 85.7%(24/28), 91.4%(32/35)였고, 오른쪽이 가까웠던 장면에서는 **41.4%(12/29)**, **72.4%(21/29)**였다. 첫 tactile을 기준으로 0.20초 관측 구간을 맞춰도 1–2개의 이후 성공률은 57.5%(50/87), 5개 이상은 87.8%(79/90)였다. [공통 시간 및 접촉 정렬 비교][stage-data]

접촉이 검출된 Scene에서, 가장 긴 연속 접촉 구간이 0.02–0.08초, 0.10–0.18초, 0.20초 이상일 때 이후 성공률은 각각 **74.5%, 79.2%, 60.6%**였다. 세 패드 이상이 한 번이라도 닿은 Scene에서 세 패드 이상 접촉을 0.10초 유지한 경우와 그보다 짧았던 경우는 **80.9%(38/47)**와 **78.1%(25/32)**였다. 첫 1초에 tactile이 검출된 136개에서 이후 성공과의 Spearman 순위 상관은 최대 접촉 패드 수 **0.246**, 가장 긴 연속 접촉 시간 **−0.123**이었다. 따라서 이 기록에서는 여러 패드가 동시에 닿는 것과 이후 성공의 관계가 더 일관되게 관측됐다. 같은 종류의 병을 옮긴 Seed 42 / Scene 0143은 첫 1초 최대 7패드로 성공했고, Seed 3566 / Scene 0007은 최대 9패드로 더 오래 접촉했지만 73.1% 개선 후 팔 과속으로 리셋되었고 최종 확보에도 실패했다. [영상 프레임 대조][touch-cases]

### Blocker 형상과 초기 배치

직립 상태의 각 Blocker 평면 외곽을 방위각별로 투영하고 최대 폭과 최소 폭의 비를 구했다. 이 비가 1.05 이하인 둥근 몸체의 병·캔·컵 다섯 종류를 근사 축대칭으로 분류했다. 나머지는 손잡이 머그 두 종류, 상자 두 종류, 납작한 병 한 종류였다. 전체 성공률은 **65.4%(142/217)**와 **63.6%(68/107)**로 1.9%p 차이였다. 왼쪽 경계가 가까운 장면에서는 근사 축대칭이 86.6%, 비축대칭이 76.3%였고, 오른쪽이 가까운 장면에서는 각각 42.9%와 47.9%였다. 양쪽 형상군 모두에서 어느 경계가 가까운지가 형상군 간 전체 차이보다 더 큰 변화를 보였다. [형상별 분모 및 방위각별 폭 비][stage-data]

비축대칭의 세부 비교에서는 손잡이 머그가 9/21(42.9%), 상자가 27/44(61.4%), 납작한 병이 32/42(76.2%)였다. 머그는 21개 중 19개에서 접촉이 검출됐고 그중 9개가 성공하였다. 표본은 작지만 머그의 낮은 성공률이 접촉 미검출만으로 설명되지는 않음을 확인했다. 형상별 물체의 크기와 초기 주변 배치가 함께 달라지므로, 특정 형상에서 접촉 후 조작이 어려웠던 이유는 별도의 통제 비교가 필요하다. [종류별 접촉과 결과 기록][stage-scenes]

![접촉 개수와 유지 시간에 따른 이후 성공률 및 형상과 배치의 관계][touch-plot]

**그림 2. 접촉과 형상에 따른 성공률.** (a–b) 시작 후 1초 시점에 아직 성공하지 않은 283개 Scene의 이후 성공률. 연속 접촉 시간은 한 개 이상의 Blocker 접촉이 이어진 가장 긴 구간이며 리셋에서 끊긴다. (c) 전체 유효 Scene의 형상·초기 경계별 성공률. 막대 위는 성공 건수와 비교 대상 건수다. [벡터 PDF][touch-pdf]

### 경로 길이와 도착까지의 배치 변화

| 지표 | 표본 | 평균 | 중앙값 | 90백분위 |
|---|---:|---:|---:|---:|
| Scene 시작부터 최초 유효 확보까지의 시간 (s) | 210 | 2.00 | 1.31 | 4.34 |
| Blocker 누적 XY 경로 길이 (mm) | 210 | 100.29 | 70.76 | 183.90 |
| Blocker 실제/참조 경로 길이 비율 | 150 | 2.67 | 1.64 | 4.89 |
| Target 도착 시 XY 변위 (mm) | 210 | 0.50 | 0.19 | 0.84 |
| 주변 물체 도착 시 평균 XY 변위 (mm) | 210 | 3.01 | 1.57 | 7.96 |
| Target·주변 물체 통합 도착 시 평균 XY 변위 (mm) | 210 | 2.87 | 1.49 | 7.62 |
| 도착 전 개별 주변 물체 최대 XY 변위 (mm) | 210 | 23.80 | 19.15 | 57.14 |

Blocker의 누적 경로와 배치 변화는 성공을 달성한 에피소드의 리셋부터 최초 유효 확보까지 측정하였다. 경로 비율의 분모는 초기 주변 물체를 고정하고 Blocker의 평면 이동과 회전을 탐색한 기하학적 참조다. 참조를 산출할 수 있었던 150개에서 실제 경로 길이 비율의 중앙값은 1.64배였다. 대표적인 성공 사례인 Seed 42 / Scene 0107에서는 최대 여섯 패드가 Blocker에 반응하였고, 79.36 mm를 이동하여 접근 영역을 확보하였다. 이때 참조 경로는 79.37 mm였으며, 주변 물체의 평균 변위는 0.08 mm, Target 변위는 0.28 mm였다. [장면별 시간·경로·이동 지표][scene-csv] · [대표 성공 영상][success-example]

전체 성공 Scene 중 206개에서 Target의 도착 시 XY 변위가 5 mm 이하였다. 개별 주변 물체의 최대 변위의 90백분위는 57.14 mm로, 일부 물체에 배치 교란이 집중되었다. 추가로 도착까지의 개별 주변 물체 최대 XY 변위에 20 mm 상한을 적용했을 때, 같은 324개 중 116개(35.8%)가 접근 영역 확보와 변위 상한을 모두 만족하였다. 이 집계는 주변 배치에 보다 엄격한 보존 조건을 적용했을 때의 성능을 나타낸다. [조건별 민감도][conditions]

![재배치 성공·부분 개선 집계 및 성공 Scene의 변위 분포][fig1]

**그림 3. 접근 영역 확보 결과와 성공 시 배치 변화.** (a) 유효 Scene 324개에서 완전 확보, 90% 이상 개선 후 미확보, 90% 미만 개선 후 미확보의 비율. (b) 성공 Scene 210개의 최초 유효 확보까지 측정한 Target 변위, 주변 물체의 도착 시 평균 변위, Scene에서 가장 크게 이동한 주변 물체의 최대 변위에 대한 누적 분포. 가로축은 작은 변위와 큰 변위를 함께 표시하기 위한 대칭 로그 축이다. [벡터 PDF][fig1-pdf]

지정된 물체에 이동이 집중됐는지는 각 성공 에피소드 안에서 짝지어 비교하였다. 최초 확보 시 Blocker의 초기 위치 대비 XY 순변위가, 그때까지 Target과 모든 주변 물체가 각각 기록한 최대 XY 변위 중 가장 큰 값보다 큰 경우는 **205/210개(97.6%)**였다. 배치가 특히 잘 보존된 사례를 살펴보기 위해 도착 전 구간에 Target 최대 변위 1 mm, 개별 주변 물체 최대 변위 10 mm의 보조 상한을 적용하였다. 두 조건을 함께 충족하면서 성공한 장면은 전체 324개 중 **73개(22.5%)**였다. 이 73개에서 Blocker 누적 이동 거리 중앙값은 **60.9 mm**였으며, **60개**에서 세 패드 이상의 동시 접촉이 0.10초 이상 이어졌다. 이 하위집단은 여러 패드를 접촉시키고 Blocker를 옮기면서 초기 주변 배치를 보존하는 조작이 반복된 사례다. [물체별 최대 변위와 접촉][positive-scenes] · [Blocker 순변위][components]

### 방향과 확보 이후 상태

Blocker를 초기 자세에서 옆으로 옮겨 접근 영역을 벗어나는 데 필요한 거리를 기준으로 좌우 중 가까운 경계를 정의하였다. 왼쪽 경계가 가까운 경우에는 **142/171개(83.0%)**, 오른쪽이 가까운 경우에는 **68/153개(44.4%)**가 성공하였다. 전체 성공 중 왼쪽으로 이동한 경우가 209개였고 오른쪽으로 이동한 경우가 1개였다. 초기 배치에서 오른쪽으로만 직선 이동이 가능하다고 분류된 23개 Scene에서도, 성공한 18개 중 17개가 왼쪽으로 나갔다.

최초 유효 확보 이후 1초 동안 성공 조건을 연속해서 유지한 Scene은 **127개**였다. 다른 47개 Scene에서는 관측 중 조건 위반이 발생하였으며, 36개에서는 조건 위반 없이 관측이 먼저 끝났다. 유지한 127개에서도 도착점에 대한 Blocker의 최대 XY 변위 중앙값은 **67.1 mm**였고, 118개에서 1초 시점에 Blocker tactile 접촉이 검출되었다. 한편 도착 후 1초 전체의 물체 기록을 확보한 동일 168개 Scene에서, 개별 주변 물체 최대 변위의 중앙값은 도착까지의 **19.90 mm**에서 도착 후 1초를 포함한 **47.14 mm**로 증가하였다. [방향·도착 후 상태 집계][conditions] · [짝지은 변위 측정][components]

![가까운 경계와 도착 방향의 관계 및 최초 확보 후 관측 상태][fig2]

**그림 4. 방향 선택과 최초 확보 이후 동작.** (a) 가까운 경계로 분류한 각 Scene의 최종 도착 방향 및 미확보 비율. (b) 첫 유효 확보 후 1초 동안 성공 조건을 유지하거나 위반한 Scene과, 1초 전에 관측이 종료된 Scene의 수. (c) 도착 후 1초 전체를 관측한 동일 168개 Scene의 도착 전·후 누적 최대 주변 물체 변위. 점선은 두 측정값이 같은 경우다. [벡터 PDF][fig2-pdf]

### 성공한 재배치에서 주변 물체는 언제, 얼마나 움직였는가

성공 210개 각각에서 최초 확보를 만든 에피소드의 리셋부터 도착 프레임까지 물체 중심의 XY 궤적을 추적하였다. Target의 누적 이동 거리 중앙값은 **0.38 mm**, 도착 시 순변위 중앙값은 **0.19 mm**였다. Target이 초기 위치에서 5 mm 이상 벗어난 장면은 4개였고 최대치는 8.00 mm였다. 주변 물체의 Scene별 물체당 평균 누적 거리는 중앙값 **2.00 mm**, 평균 순변위는 중앙값 **1.57 mm**였다. 그러나 210개 중 127개(60.5%)에서 적어도 하나의 주변 물체가 10 mm 이상 벗어났다. 이에 해당하는 물체는 전체 3,675개 중 312개(8.5%)였고, 이들이 전체 주변 물체의 누적 이동 거리 합의 **79.5%**, 도착 시 순변위 합의 **86.1%**를 차지했다. 같은 종류의 물체도 서로 다른 배치에 놓이면 별도 관측으로 집계하였다. [물체별 거리][displacement-objects]

이 312개 물체 각각에 대해 초기 위치에서 10 mm 이상 벗어난 첫 움직임이 2 mm를 넘어 시작된 시점을 구했다. Blocker도 같은 방법으로 5 mm 변위에 이른 움직임의 시작을 구해 두 시점을 비교하였다. 아래 표의 최대 변위는 초기 위치에서 가장 멀어진 거리이며, 마지막 열은 이동 개시 직전 프레임을 기준으로 한 공통 0.10초의 최대 변위다.

| 주변 물체의 이동 개시 | 물체 수 | 도착까지 최대 변위 중앙값 | 50 mm 이상 움직인 물체 | 첫 0.10초 최대 변위 중앙값 (관측 수) |
|---|---:|---:|---:|---:|
| Blocker 이동 전 | 129 | 32.0 mm | 27/129 (20.9%) | 14.9 mm (129) |
| Blocker 이동 시작 전후 40 ms 이내 | 26 | 23.5 mm | 4/26 (15.4%) | 13.8 mm (25) |
| Blocker 이동 시작 후 | 157 | 22.3 mm | 11/157 (7.0%) | 14.6 mm (133) |

이동 전 집단 129개 중 125개는 첫 Blocker tactile이 검출되기 전에 움직이기 시작했다. 이 집단은 도착까지 남은 시간이 중앙값 0.68초였고 조작 중 집단은 0.18초였다. 두 집단의 도착까지 최대 변위는 약 10 mm 차이가 났으나, 개시 직후 0.10초를 비교하면 0.3 mm 차이였다. 조작 중 집단 157개 중 24개는 그 전에 도착하여 짧은 구간의 비교에서 빠졌다. 따라서 긴 관측 구간에서 누적된 변위의 차이로 초기 충돌 강도를 판정하기 어렵다. [물체별 이동 개시와 공통 시간창][displacement-events]

큰 변위가 주로 접근 중 발생했는지를 직접 확인하기 위해, 도착 전 최대 XY 변위가 50 mm 이상인 주변 물체 42개(31개 성공 Scene)를 추렸다. 접근은 **첫 Blocker tactile 검출과 Blocker 이동 개시 중 더 이른 시점 직전까지**로 정의했다. 이 42개 중 **22개(52.4%)는 접근 중 이미 50 mm에 도달**했고, **26개(61.9%)는 자기 누적 이동 거리의 절반을 초과하는 거리를 접근 중에 이동**했다. 이 집단의 전체 궤적 길이 중 접근 단계의 비중은 58.3%였다. Scene마다 최대 변위 물체 하나만 남겨도 19/31개에서 그 물체의 누적 거리 절반 이상이 접근 단계에 집중됐다. 한편 기준을 30 mm로 낮추면 해당 물체 122개 중 접근 중 누적 거리의 과반을 기록한 물체는 54개(44.3%)였다. 접근 과정에 큰 이동이 집중되는 경향은 특히 50 mm 이상인 집단에서 관측됐다. [크기 기준별 비교][displacement-summary]

이번에는 전체 3,675개 물체에 대해 매 프레임의 이동 거리를 **실제로 움직인 시간대에** 더하였다. Blocker 조작 구간은 최초 확보까지 걸린 총시간의 **35.6%**였고 주변 물체 누적 거리의 **53.5%**를 차지했다. Blocker 이동 전에는 손 접근 구간에서 44.2%, 첫 tactile 검출 후 Blocker 이동 전 구간에서 2.3%가 누적됐다. 접촉 형성 전부터 크게 밀린 개별 물체와, 조작 중 여러 물체에 걸쳐 누적된 이동이 모두 성공 장면의 배치 변화를 설명한다. [단계별 거리와 시간][displacement-summary]

![접근·접촉·조작 구간의 누적 거리 및 이동 개시 단계별 최대 변위][displacement-plot]

**그림 5. 최초 확보까지의 배치 변화.** (a) 성공 210개에서 단계별로 합산한 시간과 이동 거리의 비중. (b) 10 mm 이상 움직인 개별 주변 물체의 이동 개시 시점별 최대 변위 분포. (c) 이동 개시 직후 같은 0.10초와 최초 확보까지의 최대 변위 중앙값. [벡터 PDF][displacement-pdf]

## Discussion

### 접촉이 재배치 성과로 연결되는 조건

성공 210개 중 **166개(79.0%)**에서는 양의 겹침 감소량의 90% 이상이 Blocker tactile이 두 프레임 연속 검출된 구간에서 발생하였다. 이는 접근 영역이 넓어지는 순간과 접촉이 시간상 일치하는 현상이 다수의 개별 장면에서 반복되었음을 보여준다. 이때 감소량은 각 스텝에서 겹침이 줄어든 양을 누적한 값이며, 왕복 중에 다시 줄어든 양도 포함한다. [장면별 접촉과 면적 변화][positive-scenes]

첫 1초에서 접촉과 이후 성공을 비교하면, 동시에 여러 패드가 닿는 자세가 Blocker를 움직여 경계를 통과할 수 있는 상태의 지표였다는 해석이 가능하다. 접촉을 오래 유지해도 거의 같은 위치에서 물체를 붙들거나 중간에 제어 제약을 위반하는 사례가 관측됐다. 예를 들어 Seed 7078 / Scene 0005는 tactile이 약 3.44초 연속 검출됐지만 99.3% 개선 상태에서 관측을 마쳤다. 반대로 첫 1초에 접촉이 검출되지 않은 147개 중 70개는 이후 성공하였다. 따라서 접촉 형성에는 시간 여유가 있고, 접촉이 형성된 뒤에는 초기 배치가 허용하는 방향으로 얼마나 조작을 이어 갈 수 있는지가 중요하다. 패드 수는 접촉 위치, 힘 및 마찰을 집약한 측정이 아니므로 파지 안정성이나 접촉 보상의 인과 효과는 이 비교에서 식별할 수 없다. [시간에 따른 접촉과 겹침 사례][contact-traces] · [영상 프레임 대조][touch-cases]

가장 늦은 성공 53개와 나머지 성공 157개 사이의 평균 확보 시간 차이 2.95초 중 약 86%는 마지막 리셋 이전에 누적되었다. 앞선 동작 구간에서 팔 과속 종료가 자주 기록되었다. 최고 개선 에피소드가 팔 과속으로 끝난 실패는 19개였고, 이 중 11개에서는 종료 0.10초 이내에 최고 개선을 기록했다. 90% 이상 개선하고 시간 종료로 끝난 실패 14개는 최고 개선 이후 기록이 중앙값 4.04초 남았으나, 판정 조건을 연속으로 만족한 시간은 중앙값 0.16초였다. 유효한 시간을 1초 이상 남겼던 사례도 6개 있었다. 이 차이는 경계 직전의 조작 실패를 해석할 때 종료 레이블과 판정 조건의 시간 이력을 함께 봐야 함을 보여준다. [Scene 시간 분해][components] · [실패 장면별 조작 기록](MULTIVIEW_RELOCATION_DISCUSSION.md#실패는-접촉-형성-이동-방향-마지막-경계-통과에서-갈린다)

### 이동 방향과 경로 길이

가까운 경계에 따른 성공률 차이는 **38.6%p**였다. 초기 배치에서 오른쪽 직선 경로만 열렸던 Scene에서도 성공 18건 중 17건이 왼쪽으로 도착하였다. 오른쪽이 더 가까웠지만 왼쪽으로 성공한 67개 중 63개(94.0%)에서는 도중에 초기보다 겹침이 20% 이상 커졌다. 왼쪽이 더 가까웠던 성공 142개에서는 15개(10.6%)에서 같은 현상이 관측되었다. 경로 참조와 실제 도착 방향이 다른 44개 Scene에서 실제 경로는 참조보다 평균 59.24 mm 길었다. 그중 **50.88 mm(86%)**는 실제 시작점과 도착점 사이의 순변위가 참조보다 긴 부분이었으며, 8.36 mm는 실제 궤적이 그 직선보다 길어진 부분이었다. 이 표본에서는 실제 도착 위치의 선택이 경로 길이와 밀접하게 연관되었다. 참조 경로는 물체의 기하학적 통과 가능성을 평가한다. 초기 손 자세와 tactile 분포가 좌우 접촉의 실행 난이도에 미치는 영향은 후속 실험에서 검증할 가설이다. [좌우 경로 사례][side-examples] · [경로 길이 분해][components]

### 배치 교란과 성공 이후의 동작

접촉을 형성하는 접근 경로와 접촉 후 Blocker의 운반 경로 모두에서 주변 배치가 변했다. 성공한 Seed 854 / Scene 0013에서는 손이 머그 옆으로 진입하는 동안 머그가 먼저 밀렸다. 파란 Blocker에 첫 tactile이 검출됐을 때 머그 변위는 이미 112.3 mm였다. 성공한 Seed 42 / Scene 0030에서는 8개 패드가 Blocker와 접촉했고 Blocker가 54.7 mm 이동한 시점에도 옆 머그 변위는 0.1 mm였다. 이후 Blocker가 머그 손잡이에 닿으면서 머그가 움직여 도착 시 46.7 mm에 이르렀다. 전체 조작 중 변위 사건 157개 중 39개에서 변위 개시 부근의 Blocker 움직임, 손–Blocker tactile, Blocker–해당 물체 충돌 메시 겹침이 함께 확인되었다. 이 39개 물체의 도착 전 최대 변위 중앙값은 24.0 mm였다. 세 신호의 동시 관측은 조작 중 Blocker를 통한 힘 전달을 뒷받침한다. 손이 접촉 자리를 만들려고 주변 물체를 의도적으로 밀었는지는 영상과 시점만으로 판별하기 어렵다. [성공 두 장면의 동기화 영상 프레임][displacement-examples] · [사건별 근거][displacement-events]

최초 확보 후 1초 동안 조건을 유지한 127개에서도 Blocker의 최대 추가 변위 중앙값은 67.1 mm였고, 118개(92.9%)에서 1초 시점에 tactile 접촉이 남아 있었다. 도착 후 1초 전체를 관측한 168개에서 개별 주변 물체의 누적 최대 변위 증가량을 Scene별로 계산했을 때 중앙값은 **15.17 mm**였고, 95개(56.5%)에서 10 mm 이상 증가하였다. Seed 7078 / Scene 0007에서도 첫 확보 때 머그의 변위는 4.9 mm였고, 5프레임(0.10초) 뒤에는 34.9 mm였다. 이러한 추가 변위와 남아 있는 접촉은 최초 확보 이후의 자세 유지와 손 이탈을 평가하는 별도의 근거가 된다. [도착 후 관측과 레이블][conditions] · [짝지은 변위 데이터][components] · [동작이 계속된 대표 영상][post-example]

### 평가 범위

성공률은 한 체크포인트에 대한 녹화 코호트의 기술 통계이다. Seed 42는 평가 가능 Scene 169개 중 113개(66.86%), 나머지 여덟 시드는 합산 155개 중 97개(62.58%)에서 성공하였다. 물리 품질 때문에 제외한 여섯 장면을 모두 미확보로 포함하는 민감도 집계는 210/330(63.64%)였다. 재생 기록에는 singularity 종료를 사용하는 설정과 관련 모션 페널티를 사용하는 설정이 함께 포함되어 있으며, 두 설정의 성공 수는 각각 75/115와 135/209였다. 배치가 짝지어진 비교가 아니므로 설정 변경 효과는 이 자료와 별도로 평가한다. 경로 비율은 참조를 산출할 수 있었던 성공 150개에 한정되며, 초기 OBB 겹침과 탐색 해상도의 영향을 받는다. [녹화별 집계 및 참조 경로 진단][official] · [상세 평가 분석](MULTIVIEW_RELOCATION_DISCUSSION.md)

## Conclusion 및 Future Work

학습 정책은 밀집 선반의 평가 가능 Scene 324개 중 210개(64.81%)에서 Blocker를 재배치하여 Target의 접근 영역을 확보하였다. 최초 확보 시 Target의 XY 변위 중앙값은 0.19 mm였다. 공통 시간창에서 다중 패드 접촉은 이후 성공과 연관됐으며, 가까운 경계가 어느 쪽인지에 따라 접촉 뒤 초기에 나타나는 겹침 변화의 방향이 달랐다. 도착 이후에는 조작이 계속되면서 주변 물체의 변위가 커지는 장면을 확인하였다. 이에 따라 다음 두 가지를 향후 연구로 다룬다.

1. **배치에 따른 재배치 방향 선택.** 210개 성공 중 209개가 왼쪽으로 도착했고, 오른쪽 직선 경로만 열린 배치에서도 성공 18개 중 17개가 왼쪽으로 갔다. 후속 구현에서는 초기 Blocker가 가까운 경계의 방향을 무작위로 정하고, 각 경계의 배치를 직접 이동·선반 앞쪽 경유·차단으로 구성하는 커리큘럼을 마련하였다. 이 구성을 이용하여 좌우 가용 경로와 초기 손 자세가 대응되는 장면에서 방향별 선택률, 접근 영역 확보율 및 이동 거리를 비교할 계획이다. 기하학적으로 열린 공간의 인식과, 해당 방향으로 유효한 접촉을 형성할 수 있는 능력을 함께 검증한다.
2. **재배치 이후의 자세 유지와 손 이탈.** 최초 확보 후 1초 동안 성공 조건을 유지한 127개에서도 Blocker의 최대 추가 변위 중앙값은 67.1 mm였고, 118개에서 1초 시점에 tactile 접촉이 검출되었다. 평가된 학습에는 이 구간을 직접 다루는 전용 보상항이 없었다. 후속 설계에 유효 성공이 확인된 뒤 Blocker 자세 유지를 보상하는 항과, 자세를 유지하면서 손의 제어 기준점을 접근 영역 입구 쪽으로 유도하는 항을 추가하였다. 이 설계의 효과는 기존 성공률과 함께 확보 후 접근 영역 유지 시간, Blocker의 추가 변위 및 접촉 해제를 비교하여 평가할 계획이다.

## 그림과 집계 재생성

```bash
archive=test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview
python src/contact_manipulation_symmetric/scripts/analyze_multiview_conditions.py \
  --recordings "$archive" --plots
python src/contact_manipulation_symmetric/scripts/analyze_multiview_contact_phases.py \
  --recordings "$archive" --plot
python src/contact_manipulation_symmetric/scripts/analyze_multiview_stages.py \
  --recordings "$archive" --plot
python src/contact_manipulation_symmetric/scripts/analyze_multiview_displacement_phases.py --recordings "$archive" --plot
python src/contact_manipulation_symmetric/scripts/analyze_multiview_target_protection.py --recordings "$archive"
python src/contact_manipulation_symmetric/scripts/plot_multiview_manuscript.py \
  --discussion "$archive/evaluation_discussion"
```

후속 구현 확인은 `origin/main`의 `4455904`를 기준으로 하였다. 배치 커리큘럼은 `mdp/curriculums.py`, 확보 후 보상 설계는 `mdp/rewards.py`의 `blocker_pose_hold`와 `eef_access_front`에 있다. 해당 설정 파일에는 두 보상항의 기본 weight가 0으로 정의되어 있다. 두 항을 활성화한 설정의 성능은 후속 비교에서 검증할 예정이다.

[official]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_metrics_qc_latest/report.md
[scene-csv]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_metrics_qc_latest/scenes.csv
[positive-scenes]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/scene_comparisons.csv
[conditions]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/condition_summary.json
[components]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/scene_metric_components.csv
[stage-data]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/stage_summary.json
[stage-scenes]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/stage_scene_comparisons.csv
[stage-plot]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/manuscript_figures/stage_progression.png
[stage-pdf]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/manuscript_figures/stage_progression.pdf
[touch-plot]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/manuscript_figures/contact_and_shape.png
[touch-pdf]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/manuscript_figures/contact_and_shape.pdf
[touch-cases]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/examples/contact_count_counterexamples.jpg
[fig1]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/manuscript_figures/fig01_relocation_performance.png
[fig1-pdf]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/manuscript_figures/fig01_relocation_performance.pdf
[fig2]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/manuscript_figures/fig02_direction_and_post_arrival.png
[fig2-pdf]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/manuscript_figures/fig02_direction_and_post_arrival.pdf
[contact-traces]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/clearance_contact_trace_examples.png
[side-examples]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/examples/side_selection.jpg
[post-example]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/examples/contact_phase_7078_7.jpg
[success-example]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/model_88700-1796815226510569146/scene_0107/perspective_zoom.mp4
[displacement-objects]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/displacement_phase_objects.csv
[displacement-events]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/displacement_phase_events.csv
[displacement-summary]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/displacement_phase_summary.json
[displacement-plot]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/manuscript_figures/displacement_by_phase.png
[displacement-pdf]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/manuscript_figures/displacement_by_phase.pdf
[displacement-examples]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/examples/success_neighbor_onset_comparison.jpg
