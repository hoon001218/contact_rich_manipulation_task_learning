# Blocker 재배치 평가 결과와 논의

2026-12-10 · 체크포인트 `model_88700.pt`

한 Scene의 8초를 **하나의 시행**으로 집계했다. Scene 안에서 리셋하고 다시 조작한 경우에도 같은 시행이며, 유효한 Access 확보가 한 번이라도 있으면 성공으로 판정했다. 완성된 330개 Scene 중 물리 품질 문제 6개를 제외한 **324개 가운데 210개가 성공했다(64.81%)**. 이 결과를 해석하려면 초기 배치가 주는 선택지, Blocker가 실제로 움직인 방향, 확보한 뒤의 상태를 함께 봐야 한다. [확정 평가 기준](MULTIVIEW_RELOCATION_EVALUATION.md) · [최종 평가 집계][baseline]

## 전체 지표에서 읽히는 동작

| 측정값 | 평균 | 중앙값 | 90백분위 |
|---|---:|---:|---:|
| 성공 210개의 Scene 시작부터 첫 유효 확보까지 | 2.00 s | 1.31 s | 4.34 s |
| 성공 210개의 Blocker 누적 XY 이동 | 100.3 mm | 70.8 mm | 183.9 mm |
| 성공 중 참조가 있는 150개의 실제/참조 경로 길이 비율 | 2.67배 | 1.64배 | 4.89배 |
| 성공 210개의 Target 도착 시 XY 변위 | 0.50 mm | 0.19 mm | 0.84 mm |
| 성공 210개의 주변 물체 도착 시 평균 XY 변위 | 3.01 mm | 1.57 mm | 7.96 mm |
| 성공 210개의 Target·주변 물체 통합 도착 시 평균 XY 변위 | 2.87 mm | 1.49 mm | 7.62 mm |
| 성공 210개의 개별 주변 물체 중 도착 전 최대 XY 변위 | 23.80 mm | 19.15 mm | 57.14 mm |
| 실패 114개의 최대 유효 겹침 제거율 | 35.4% | 22.7% | 91.7% |

**성공한 Scene은 대체로 초반에 Access를 확보했지만, 뒤늦게 성공하거나 긴 거리를 이동한 사례도 있었다.** 첫 확보까지 걸린 시간은 중앙값 1.31초에서 90백분위 4.34초까지 벌어졌고, 실제 이동 거리도 중앙값 70.8 mm에서 90백분위 183.9 mm까지 늘어났다. 따라서 성공률은 8초 안에 한 번 도달할 가능성을 보여주며, 성공한 경우 얼마나 빨리, 얼마나 적게 움직여 달성했는지는 시간과 경로 지표에서 읽을 수 있다. 시간은 Scene 시작부터, 누적 경로는 첫 유효 도착을 만든 에피소드에서 해당 도착까지 측정했다. [장면별 결과와 경로][scenes] · [시간 및 변위 분포][condition-summary]

**늦은 성공의 시간 차이는 대부분 성공을 만든 조작 구간이 시작되기 전에 쌓였다.** 가장 늦은 성공 53개와 나머지 157개의 평균 도착 시간은 4.20초와 1.25초였다. 차이 2.95초 가운데 2.53초(86%)는 이전 리셋 구간에 누적됐고, 마지막 리셋부터 첫 tactile까지의 차이는 0.05초, 첫 tactile부터 확보까지의 차이는 0.38초였다. 느린 53개의 선행 구간 종료 150건 중 134건에 팔 과속이 기록됐다. 이는 같은 Scene 안의 경과 시간과 리셋 원인을 설명한다. 예외도 있었다. Seed 42 / Scene 0056은 첫 tactile까지 3.88초가 걸렸고, Seed 1273 / Scene 0005는 첫 tactile 0.54초 이후 확보까지 4.40초를 더 썼다. [시간 구성과 장면별 데이터][metric-components-data]

**Target은 대체로 제자리에 있었고, 주변 배치의 변화는 일부 물체에 집중됐다.** 도착 때 주변 물체 평균 변위는 중앙값 1.57 mm지만, 도착 전에 가장 많이 움직인 물체를 기준으로 하면 중앙값이 19.15 mm다. 개별 최대 변위의 90백분위는 57.14 mm였다. 여러 물체의 이동량을 평균하면 한두 물체가 크게 이동한 장면도 조용해 보일 수 있다. 실제로 도착 전 개별 주변 물체 변위에 20 mm 상한을 추가하면 통과는 116/324 Scene(35.8%)으로 줄었다. 이 비교에는 같은 Scene 안에서 상한을 만족하며 성공한 모든 재시도가 포함된다. [변위 분포][direction-plot] · [변위 상한 민감도][condition-plot]

**실패의 중심은 큰 잔여 겹침에 있고, 일부는 완전 확보 직전까지 갔다.** 114개 중 104개에서 유효한 면적 개선이 있었지만, 제거율 중앙값은 22.7%였다. 90% 이상 제거한 16개를 모두 통과시켜도 226/324(69.8%)다. 이 차이는 경계 가까이에서 멈춘 사례의 비중을 보여주고, 나머지 실패에서는 Blocker를 Access 밖으로 충분히 보내는 동작 자체를 살펴볼 필요가 있다. [개선율 분포와 판정 민감도][condition-plot]

![전체 Scene의 겹침 제거 기준, 실패 개선 폭, 주변 물체 이동 상한, 도착 후 유지 비교][condition-plot]

## 방향 선택이 성공 여부와 경로 길이를 함께 설명한다

초기 자세에서 왼쪽 경계가 가까운 장면은 **142/171개(83.0%)**, 오른쪽 경계가 가까운 장면은 **68/153개(44.4%)**가 성공했다. 여기서 가까운 쪽은 Blocker를 회전 없이 옆으로 옮겨 전체 외곽을 Access 밖으로 보내는 데 필요한 거리로 정했다. 주변 물체 수가 적은 구간부터 많은 구간까지 같은 방향 차이가 나타났고, 초기 겹침 면적의 네 사분위에서는 성공이 각각 47·56·56·51개로 일관된 증가나 감소가 없었다. 이 자료에서 물체 수와 초기 겹침량보다 **어느 방향이 가까운지**가 성공률 차이를 더 잘 드러낸다. [초기 배치와 방향별 집계][comparisons]

가까운 경계와 실제로 열린 경로는 다를 수 있다. 초기 주변 물체를 고정하고 Blocker의 초기 자세를 유지한 채 좌우 직선 이동을 검사하니, 오른쪽 직선 경로만 열린 23개 중 18개가 성공했고 **17개는 왼쪽**으로 나갔다. 전체 성공도 왼쪽 209개, 오른쪽 1개였다. 오른쪽 직선 공간이 보장된 장면에서도 왼쪽 선택이 반복됐으므로, 오른쪽 목적지의 공간 유무만으로 이 편향을 설명하기는 어렵다. 이 검사는 회전이나 우회를 포함하는 모든 이동 경로와 로봇 손의 접근 가능성을 각각 따로 남겨 둔다. [좌우 이동 영상][side-examples]

경로가 길어진 이유도 사례마다 구분할 수 있다. Seed 42 / Scene 0130은 오른쪽으로 55.2 mm, 왼쪽으로 159.5 mm의 참조가 있었고, 실제로는 앞쪽과 왼쪽을 향해 대각선으로 205.0 mm를 이동했다. 시작과 도착 위치 사이 직선 거리만 201.0 mm였으므로, 이 장면의 긴 이동은 대부분 선택한 도착점에서 생겼다. Seed 2233 / Scene 0013도 4.8 mm의 오른쪽 참조 경로가 있는 설탕 상자를 Access를 가로질러 왼쪽으로 172.9 mm 옮겼다. 반면 오른쪽 성공인 Seed 42 / Scene 0055는 상자를 뒤쪽과 오른쪽으로 밀어냈고 최초 도착까지 패드 하나가 마지막 세 프레임에 반응했다. 이 사례가 확인해 주는 동작은 짧은 접촉으로 오른쪽 경계를 넘기는 것이며, 오른쪽으로 감싸 옮기는 능력에 대한 증거는 이 녹화에서 제한적이다. [사례별 좌우 참조][two-sides] · [좌우 이동 영상][side-examples]

방향 선택의 영향은 실제/참조 비율에서도 보인다. 참조와 같은 방향으로 간 106개의 중앙값은 1.59배, 다른 방향으로 간 44개는 2.19배였다. 전체 비율의 평균 2.67배에는 짧은 분모의 영향도 있다. 참조가 10 mm 이상인 141개로 보면 평균은 1.91배, 중앙값은 1.60배다. 반대로 1배 미만인 32개 중 31개는 도착 OBB가 고정된 초기 장애물 OBB와 겹쳤다. 정책은 주변 물체가 움직일 수 있는 환경에서 평가했고, 참조는 초기 주변 물체를 고정한 기하 경로를 사용했다. Seed 42 / Scene 0147에서는 회전 격자를 10°에서 5°로 줄이자 참조가 122.67 mm에서 48.06 mm로 바뀌어 탐색 해상도 자체도 비율에 영향을 줬다. 참조가 없는 60개의 실제 이동 중앙값은 151.8 mm로, 참조가 있는 150개의 67.5 mm보다 길었다. **1.64배는 비교 가능한 표본의 대표값**으로 해석하는 편이 적절하다. [장면별 경로 데이터][scenes]

실제 경로의 초과 길이는 **실제 궤적에서 순변위를 뺀 길이**와 **순변위에서 참조 길이를 뺀 차이**로 분해할 수 있다. 전체 150개에서는 평균 초과 30.21 mm 중 8.55 mm가 궤적에서, 21.66 mm가 순변위와 참조의 차이에서 왔다. 방향이 달랐던 44개에서는 평균 59.24 mm 중 각각 8.36 mm와 50.88 mm였다. 큰 경로 비율은 대체로 실제 도착점까지의 거리가 참조 경로보다 길어진 결과였다. Seed 8355 / Scene 0009처럼 같은 방향에서도 궤적이 순변위보다 29.52 mm 길었던 경우는 이동 경로 자체의 개선 여지가 있는 사례다. 순변위와 참조의 차이에는 참조와 실제 경로의 허용 조건 차이도 반영된다. [경로 길이의 구성][component-plot]

![초기 배치에서 가까운 경계, 참조 방향 대비 실제 도착 방향, 경로 비율과 변위 분포][direction-plot]

## 주변 물체는 어느 단계에서 움직였는가

### 성공을 만든 동작에서 이동 크기를 비교한 결과

같은 210개 성공 Scene에서 **최초 확보를 만든 에피소드의 리셋부터 도착까지** 비교했다. 프레임 사이 XY 이동을 더한 값이 누적 거리이고, 초기 위치로부터 가장 멀리 벗어난 거리가 최대 변위다. Target 누적 거리는 평균 0.80 mm, 중앙값 0.38 mm였고, 도착 순변위는 평균 0.50 mm, 중앙값 0.19 mm였다. 각 Scene에서 주변 물체별로 평균한 누적 거리는 전체 Scene 평균 3.43 mm, 중앙값 2.00 mm였으며, 도착 순변위는 각각 3.01 mm, 1.57 mm였다. Target 보호는 성공 판정에 포함된다. 성공 구간 중 5 mm 이상 움직인 Target은 4개(이동 전 2개, 이후 2개)였고 모든 Target의 최대 변위가 8.01 mm 미만이었다. Target의 큰 이동 원인 비율을 추정하기에는 사례가 적다. [물체별 누적 거리·최대 변위·도착 변위][dist-objects]

주변 물체 3,675개 중 10 mm 이상 움직인 312개에 전체 누적 거리의 79.5%, 도착 순변위 합의 86.1%가 집중됐다. **장면 단위로는** 이런 물체가 0개인 성공이 83개, 1개가 47개, 2개가 34개, 3개 이상이 46개였다. 따라서 개별 물체 다수가 제자리에 머물렀던 것과 성공 장면의 60.5%에서 적어도 하나가 눈에 띄게 움직였던 현상이 함께 성립한다. [단계별 합계와 Scene별 개수][dist-summary]

논문용 최대 XY 순변위 막대그래프는 성공 에피소드 210개에서 주변 물체 3,675개를 집계했다. 0–10 mm 구간은 3,363개(91.51%), 50 mm 이상 구간은 42개(1.14%)였다. 삽입 그래프에서 10 mm 이상 구간을 확대했으며 분모는 전체 주변 물체 수를 사용했다. [Times New Roman이 포함된 벡터 PDF][neighbor-max-displacement-pdf] · [구간별 데이터][neighbor-max-displacement-csv]

| 10 mm 이상 움직인 물체의 이동 개시 | 해당 물체 수 / 해당 Scene 수 | 최대 변위 평균 / 중앙값 / 90백분위 | 50 mm 이상 비율 | 첫 0.10초 최대 변위 중앙값 |
|---|---:|---:|---:|---:|
| Blocker 이동 전 | 129 / 50 | 35.6 / 32.0 / 62.1 mm | 27/129 (20.9%) | 14.9 mm (129개) |
| 이동 시작 ±2프레임 | 26 / 19 | 29.6 / 23.5 / 61.1 mm | 4/26 (15.4%) | 13.8 mm (25개) |
| Blocker 이동 중 | 157 / 90 | 25.4 / 22.3 / 44.5 mm | 11/157 (7.0%) | 14.6 mm (133개) |

한 Scene에서 여러 물체가 서로 다른 단계에 움직일 수 있다. 표에서 물체는 한 번씩만 세고 Scene은 행 사이에서 중복된다. 이동 전 집단 129개 중 125개는 첫 Blocker tactile 전에, 4개는 첫 tactile 이후 Blocker가 움직이기 전에 이동을 시작했다. 5 mm와 20 mm로 선별 기준을 바꿔도 이동 전·중 최대 변위 중앙값은 각각 28.8·16.7 mm, 38.5·31.2 mm로 순서가 같았다. 다만 두 단계의 사건이 모두 있었던 17개 Scene 안에서 각 단계의 물체별 최대 변위 중앙값을 짝지어 비교하면, 9개에서 이동 전이 컸고 8개에서 이동 중이 컸다. 짝지은 차이의 중앙값은 이동 전이 1.65 mm 큰 수준이었다. 따라서 전체 물체 집단의 약 10 mm 차이를 모든 배치의 단계 차이로 일반화하기 어렵다. [물체별 단계와 동일 Scene 짝비교][dist-summary]

이동 개시 직전부터 최초 확보까지 남은 시간이 이동 전 집단은 중앙값 0.68초, 이동 중 집단은 0.18초였다. 직전 위치를 기준으로 처음 0.10초만 관측하면 두 집단의 최대 변위 차이는 0.3 mm였다. 최초 확보가 빨라 0.10초를 채우지 못한 이동 중 사건 24개는 이 비교에서 제외했다. 따라서 움직임이 시작된 때와 총 변위는 알 수 있지만, 접촉 충격의 크기나 정책의 의도는 별도로 검증해야 한다. 실제 이동 거리를 프레임마다 발생 단계에 배분하면 전체 주변 궤적 길이의 44.2%가 접근 중, 2.3%가 첫 tactile과 Blocker 이동 사이, 53.5%가 Blocker 이동 개시 이후에 누적됐다. 이동 개시가 tactile 검출보다 빨랐던 59개 Scene에서도 이동 개시부터 조작으로 분류했다. 작은 물리 흔들림도 누적 거리에는 포함된다. [단계별 거리 그림][dist-plot] · [두 성공 장면의 프레임 비교][dist-examples]

초기 배치로 층화했을 때 오른쪽 경계가 가까웠던 성공 68개 중 56개(82.4%), 왼쪽이 가까웠던 142개 중 71개(50.0%)에서 주변 물체가 10 mm 이상 움직였다. 두 집단의 Blocker 경로 길이 중앙값은 각각 174.5 mm와 61.5 mm였고, 가장 많이 밀린 주변 물체의 최대 변위 중앙값은 37.8 mm와 9.8 mm였다. Target의 최대 변위 중앙값은 0.24 mm와 0.20 mm로 유사했다. 더 먼 경계로 횡단하는 동작을 자주 보인 배치에서 성공하더라도 그 과정의 부담이 주로 주변 물체에 나타난 것이다. 초기 배치를 짝지어 경로만 바꾼 실험은 아니므로 경로 길이의 독립적 인과 효과는 식별되지 않는다. [초기 경계·경로·주변 변위][comparisons]

**큰 변위가 발생한 시점과 공간 확보의 의도.** 성공 에피소드에서 최대 변위 50 mm를 넘거나 도달한 주변 물체 42개 중, 22개는 첫 Blocker tactile과 Blocker 이동이 모두 시작되기 전에 이미 그 기준에 도달했다. 26개는 총 궤적 길이의 과반을 이 접근 단계에 이동했다. 큰 이동의 정의를 *누적 거리* 50 mm 이상으로 바꿔도 27/49개(55.1%)에서 누적 거리의 과반이 접근 중 발생했다. 성공 8355/0004에서는 손이 크래커 상자를 밀며 머스터드 Blocker에 접근했다. Blocker 첫 tactile 시 상자는 이미 79.6 mm 밀렸고 Blocker는 0.4 mm 움직였다. 3566/0018에서는 손 가까이 있던 병이 먼저 밀리고 머그가 뒤따라 움직였다. 따라서 이 비율에는 접근 중 손이 직접 민 물체와 주변 물체를 통해 함께 밀린 물체가 모두 들어간다. 각 물체를 옮기는 동작이 성공에 필요했는지, 정책이 이를 의도했는지는 해당 비율에서 식별되지 않는다. [변위 크기별 단계 집계][dist-summary] · [8355/0004 영상](../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/model_88700-1796806225058877130/scene_0004/perspective_zoom.mp4)

### 같은 Scene의 도착 전 재시도까지 포함한 발생 시점

10 mm 이상 움직인 주변 물체를 대상으로 그 변위가 2 mm부터 이어지기 시작한 시점을 찾았다. 이를 Blocker의 첫 tactile 검출과 첫 의미 있는 XY 이동에 맞췄다. Blocker 이동은 5 mm에 도달한 변위 구간의 시작을 사용했으며, 시작 시점 기준 ±2프레임(40 ms)의 겹침은 따로 표시했다. 접근 중 수차례 움직인 물체나 재시도가 있더라도 아래 표에는 각 Scene의 가장 이른 해당 사건을 한 번만 넣었다. 성공 Scene은 첫 유효 확보까지, 실패 Scene은 사용 가능한 녹화 구간을 조사했으므로 두 그룹의 발생률에는 관측 시간 차이가 있다. [장면별 사건과 판정 시점][contact-events]

| 10 mm 이상 움직인 첫 주변 물체의 변위 개시 | 성공 210개 | 실패 114개 |
|---|---:|---:|
| Blocker 이동과 첫 tactile 검출 이전 | 54 | 29 |
| 첫 tactile 검출 후, Blocker 이동 이전 | 1 | 1 |
| Blocker 이동 시작 ±2프레임 | 14 | 11 |
| Blocker 이동이 시작된 다음 | 63 | 39 |
| 해당 범위에서 10 mm 이상 변위 미관측 | 78 | 34 |

두 단계가 모두 중요했다. 성공 Scene에서 기준을 5 mm로 바꾸면 tactile 전 61개와 이동 시작 후 71개였고, 20 mm에서는 각각 46개와 45개였다. 자동 집계는 **변위가 시작된 순서**를 보여준다. 이동 시작 이후에는 손이 Blocker를 다시 잡으려고 주변 물체에 닿는 경우도 포함될 수 있다. 센서가 없는 손 부분의 접촉과 물체 쌍별 접촉력은 영상과 기록의 범위에서만 판단할 수 있다. [변위 기준 민감도][contact-summary]

### 50 mm 이상 움직인 주변 물체의 초기 위치

평가 가능한 324개 Scene에서 Blocker 초기 OBB 중심을 원점으로 두고, 주변 물체 5,697개의 초기 XY 중심을 겹쳤다. 각 물체의 이동은 에피소드별 리셋 위치 대비 최대 XY 순변위로 측정했다. 성공은 앞선 재시도를 포함해 최초 확보까지, 실패는 기록 종료까지 관측했다. 한 물체는 같은 Scene에서 한 번 집계했다. 이 범위에서 50 mm 이상 움직인 주변 물체는 70개 Scene에서 115개였다. 성공은 3,675개 중 46개, 실패는 2,022개 중 69개였다. 성공 에피소드의 리셋부터 최초 확보까지만 보면 기존 집계와 동일한 42개였다. [초기 위치 분포][neighbor-position] · [물체별 좌표와 변위][neighbor-samples]

| Blocker 기준 초기 위치 | 주변 물체 전체 | 50 mm 이상 움직인 물체 | 위치별 발생률 |
|---|---:|---:|---:|
| 왼쪽 앞 | 788개 | 23개 | 2.92% |
| 오른쪽 앞 | 898개 | 60개 | 6.68% |
| 왼쪽 뒤 | 2,227개 | 7개 | 0.31% |
| 오른쪽 뒤 | 1,784개 | 25개 | 1.40% |

오른쪽 앞에는 주변 물체 전체의 15.8%가 있었지만, 50 mm 이상 움직인 물체의 52.2%가 이곳에서 출발했다. 특히 Blocker 중심으로부터 150 mm 이내인 오른쪽 앞은 44/107개(41.1%)에서 큰 변위가 관측됐다. 전체 방향에서 150 mm 이내와 바깥의 발생률은 각각 11.08%와 0.87%였다. 첫 Blocker tactile 검출과 Blocker 이동 시작 전에 50 mm에 도달한 40개는 모두 오른쪽에서 시작했고, 그중 30개가 오른쪽 앞에 있었다. 오른쪽 앞의 교란 중 절반은 Blocker 조작이 시작되기 전에 이미 50 mm에 도달했다. [위치별 집계][neighbor-spatial]

**확보 이후까지 보면 왼쪽 교란이 두드러졌다.** 성공·실패 모두 8초 전체를 관측하면 329개 중 234개(71.1%)가 Blocker의 왼쪽에서 출발했다. 최초 확보 이후에 처음 50 mm에 도달한 214개 중 185개가 바로 그 성공 에피소드에서 발생했고, 그중 184개는 초기 위치가 왼쪽이었다. 최초 확보까지는 오른쪽 앞 물체의 교란이, 이후에는 왼쪽 물체의 교란이 두드러졌다. 왼쪽 재배치가 대부분인 정책의 동작과 일관되며, 직접 접촉과 주변 물체를 거친 연쇄 이동의 비율은 이 위치 집계에서 식별되지 않는다. [같은 색 범위로 비교한 관측 구간별 분포][neighbor-window]

### 성공 장면에서 Blocker와 주변 물체 사이의 초기 거리

성공 210개에서 최초 확보를 만든 에피소드의 리셋부터 확보까지 비교했다. Blocker와 주변 물체의 초기 OBB 중심 사이 XY 거리 중앙값은 주변 물체 전체 3,675개에서 271.1 mm(사분위 범위 194.1–368.8 mm), 최대 XY 순변위 50 mm 이상인 42개에서 136.1 mm(114.1–177.8 mm)였다. 전체 주변 물체의 27.1%(997/3,675)가 200 mm 이내에서 시작했고, 큰 변위의 97.6%(41/42)가 같은 범위에 있었다. 200–250 mm에서 1/618개가 50 mm 이상 움직였고, 해당 초기 거리는 202.5 mm였다. 250 mm 이상인 2,060개에서는 50 mm 이상 변위가 관측되지 않았다. [거리 누적분포와 구간별 발생률][neighbor-distance] · [거리 구간 CSV][neighbor-distance-bands]

50 mm 이상 움직인 42개 물체의 초기 중심 간 평균 거리는 142.9 mm다. Seed 854 / Scene 0013의 성공 에피소드 첫 Top View 프레임에 이 거리의 원을 Blocker 초기 중심에 맞춰 그렸다. 노란 점 세 개는 이 장면에서 실제로 50 mm 이상 움직인 물체의 초기 중심이다. [평균 거리 원을 그린 초기 배치][neighbor-mean-circle]

50 mm 이상 움직인 주변 물체가 있었던 성공 장면 31개를 모두 같은 축척으로 배열했다. 각 패널은 최초 성공 에피소드의 첫 Top View 프레임이며, 같은 반지름의 원과 해당 장면에서 50 mm 이상 움직인 물체의 초기 중심을 함께 표시한다. [성공 장면 31개의 초기 배치][neighbor-mean-circle-gallery]

### 큰 변위의 시작 시점과 좌측 운반 중 동반 이동

성공 장면의 50 mm 이상 변위 사례 42개에서, 처음 50 mm에 도달한 변위가 이어지기 시작한 프레임을 찾았다. 시작은 그 프레임에 앞서 순변위가 마지막으로 2 mm 미만이었던 직후다. Blocker 자체의 이동 시작은 같은 방법을 5 mm 도달 시점에 적용했다. 주변 물체 27개는 Blocker tactile과 이동 전에 시작했고, 4개는 Blocker 이동 시작 ±2프레임에, 11개는 그 이후에 시작했다. 접근 중 이미 50 mm에 도달한 사례는 22개였고, 궤적의 절반 이상이 접근 중에 누적된 사례는 26개였다. [42개 물체의 시간·방향·메시 검사 기록][neighbor-disturbance-events]

이동 시작 전후 40 ms에 포함된 물체 4개는 3개 장면에서 나왔다. 모두 Blocker 첫 접촉에서 패드 하나가 반응했고, 주변 물체가 50 mm에 도달할 때까지 Blocker 최대 동시 접촉은 한 패드였다. 해당 프레임의 Blocker 순변위는 7.4–15.2 mm였다. 42 / 0013과 42 / 0045에서는 손이 접근하는 동안 Blocker가 왼쪽, 손 오른편의 설탕 상자와 토마토 캔은 오른쪽으로 움직였다. 8355 / 0000은 엄지가 앞쪽 설탕 상자에 닿고, 20 ms 뒤 뒤쪽 상자가 움직였다. 두 상자의 충돌 형상 간격은 그사이 0.42 mm에서 0.02 mm로 줄었다. 영상과 기하는 앞 상자가 뒤 상자를 민 것으로 해석하는 근거다. [경계 구간 세 장면의 Top View][neighbor-boundary-figure]

Blocker가 움직인 뒤 시작한 11개 가운데 10개는 주변 물체가 Blocker 왼편에 있었고, 변위 시작 ±2프레임에서 둘 다 왼쪽으로 2 mm 이상 이동했으며 같은 구간에서 Blocker tactile이 검출됐다. 10개는 8개 Scene에 있었다. 3개에서 같은 시간창에 Blocker와 해당 물체의 충돌 형상 겹침을 확인했다. 8개 중 5개에는 오른쪽 참조 경로가 있었으며 실제로는 모두 왼쪽으로 재배치했다. 이 지표는 조작 중 같은 방향으로 움직인 사례를 수치로 보여주고, 물체 사이 힘 전달은 영상과 충돌 형상을 대조해 확인한다.

Seed 8355 / Scene 0004에서는 손끝이 크래커 상자를 밀었고, Blocker 첫 tactile 시점에 상자는 79.6 mm, Blocker는 0.4 mm 움직였다. Seed 42 / Scene 0149에서는 왼쪽으로 이동하던 설탕 상자 Blocker가 왼편 설탕 상자와 맞닿아 옆 상자가 최대 64.8 mm 이동했다. Seed 3566 / Scene 0018에서는 손이 머스터드 병을 먼저 밀었고 그 병을 거쳐 머그까지 움직였다. 접근 중 변위에는 직접 접촉과 물체 사이 연쇄 이동이 모두 포함된다. [두 대표 장면의 Top View와 시간에 따른 변위][neighbor-disturbance-figure]

### 오른쪽 대안에서 크게 움직였던 주변 물체를 피할 수 있는가

오른쪽 참조 경로가 있었지만 왼쪽으로 Blocker와 주변 물체가 함께 이동한 5개 Scene을 다시 계산했다. 초기 배치의 오른쪽 경로와, 성공 에피소드에서 첫 Blocker tactile이 검출됐을 때의 물체 자세를 고정해 새로 탐색한 오른쪽 경로를 비교했다. 각 경로에서 회전하는 Blocker 평면 외곽과 실제로 50 mm 이상 움직였던 주변 물체 6개의 초기 또는 접촉 시점 외곽 사이 최소 간격을 계산했다. [프레임별 배치를 사용한 거리 CSV][right-avoidance-csv]

| Seed / Scene | 초기 오른쪽 경로의 해당 물체 최소 간격 | 첫 tactile에서 다시 탐색한 경로의 해당 물체 최소 간격 | 첫 tactile 경로의 다른 물체까지 최소 간격 |
|---|---:|---:|---:|
| 42 / 0084 | 컵 10.5 mm, 캔 50.5 mm | 컵 10.4 mm, 캔 50.7 mm | 0.43 mm |
| 42 / 0149 | 89.0 mm | 86.6 mm | 27.82 mm |
| 2233 / 0012 | 110.4 mm | 111.2 mm | 0.95 mm |
| 2233 / 0013 | 87.8 mm | 87.4 mm | 11.75 mm |
| 7078 / 0011 | 109.6 mm | 109.6 mm | 11.27 mm |

다섯 장면 모두 첫 tactile 시점의 Blocker 자세에서 오른쪽 경로가 존재했고, 그 경로에서는 Blocker 외곽이 크게 밀렸던 여섯 물체를 피했다. 2233 / 0013은 초기 yaw를 유지하고 오른쪽으로 26.9 mm 직선 이동하는 경로도 유효했다. 42 / 0149의 초기 참조 경로는 4.6 mm의 중심 이동과 약 55°의 yaw 회전을 조합한다. 42 / 0084와 2233 / 0012에서는 같은 경로가 다른 물체에 1 mm 이내까지 가까워졌다. 계산 범위는 Blocker와 선반 위 물체의 평면 기하이며, 손과 팔의 충돌, 접촉을 유지하는 힘, 오른쪽 동작의 정책 실행 여부는 별도 실험으로 확인해야 한다. [실제 이동과 첫 tactile 기준 오른쪽 경로][right-avoidance-figure]

영상에서 두 기전이 실제로 확인된다. Seed 8355 / Scene 0019에서는 손가락 바깥쪽이 옆 컵을 먼저 밀었고, Blocker 첫 tactile을 검출한 프레임 232에는 옆 컵이 이미 **99.9 mm** 이동했다. Seed 42 / Scene 0030에서는 프레임 60에 Blocker가 이미 **96.6 mm** 이동했고 **8개 패드**가 반응했다. 이동 방향에 놓인 머그 손잡이로 Blocker가 들어가면서 옆 머그가 움직였고 같은 시점 근처에 물체 쌍의 메시 겹침도 검출됐다. 성공 장면의 이동 시작 이후 변위 사건 185건 가운데 143건에서 사건 전후의 Blocker 이동과 tactile 접촉이 함께 있었고, 그중 43건에서는 해당 물체와 Blocker의 메시 겹침도 기록됐다. 이는 영상으로 전달 경로를 확인할 대상을 좁혀 준다. [접촉 전 손이 옆 컵을 미는 사례][contact-approach] · [Blocker 이동 중 머그가 밀린 사례][contact-transport]

`object_collision` 항은 주변 물체 OBB 모서리 속도의 합으로, 손이 직접 건드렸을 때와 Blocker를 통해 힘이 전달됐을 때 모두 비용이 생긴다. 성공을 만든 구간에서 첫 tactile과 Blocker 2 mm 변위 중 어느 신호도 기록되기 전은 전체 스텝의 **62.3%**, 누적 비용의 **50.7%**였다. 두 신호가 나타난 뒤 현재 tactile도 있는 구간은 **27.8%**의 스텝에서 비용의 **35.5%**가 나왔다. 접촉을 만들기 전에도 비용이 많이 쌓였고, 조작 중에는 스텝당 비용이 더 컸다. [보상 계산 코드](../src/contact_manipulation_symmetric/contact_manipulation_symmetric/mdp/rewards.py#L560) · [단계별 보상 집계][contact-summary]

![주변 물체가 처음 크게 움직이기 시작한 단계][contact-plot]

## 실패는 접촉 형성, 이동 방향, 마지막 경계 통과에서 갈린다

Scene 전체의 유효 구간에서 손이 Blocker OBB에 근접한 사례는 324/324개였다. 시작 후 1초 내 근접과 tactile 검출은 성공 Scene에서 각각 197/210개와 140/210개, 실패 Scene에서 74/114개와 37/114개였다. 실패만 보면 48개는 물체 근처까지 접근한 뒤에도 tactile이 검출되지 않았고, 37개는 접촉 후에도 초기 겹침의 절반을 제거하지 못했다. 이 37개 중 30개는 접촉 위치를 기준으로 20 mm 이상 물체를 옮겼다. 나머지 29개는 접촉 후 절반 이상을 확보한 뒤 최종 조건에 도달하지 못했다. 90% 이상 개선한 16개에서는 모두 접촉이 검출됐으며, 12개에서 패드 세 개 이상이 5스텝 연속 반응했다. [단계별 Scene 기록][stage-scenes] · [실패 장면별 접촉과 면적 기록][failure-detail]

**성공에서 면적 감소가 생긴 시점은 주로 연속 tactile 구간이었다.** 유효한 연속 프레임 사이에서 면적이 0.05 mm² 넘게 줄어든 양을 더하고 Scene마다 같은 가중치로 평균하면, 성공의 감소량 중 **92.5%**가 두 프레임 연속으로 Blocker tactile이 있었던 곳에서 나왔다. 5%p 이상 개선한 실패 84개에서는 **34.4%**였다. 첫 접촉 후 0.20초를 같은 에피소드 안에서 유효하게 관측했고 그 안에 이미 성공하지 않은 사례만 비교하면, 왼쪽 경계가 가깝던 장면의 겹침 제거율 변화는 이후 성공 +48.8%p, 실패 +14.5%p였고, 오른쪽이 가깝던 장면에서는 성공 −36.7%p, 실패 −16.5%p였다. 오른쪽이 가까운 장면에서 초기 왼쪽 이동의 중앙값은 성공 50.1 mm, 실패 5.7 mm였다. 초기 제거율이 악화된 성공군도 실제로는 먼 왼쪽 경계를 향해 빠르게 이동하고 있었다. [접촉 여부에 따른 면적 감소 집계][condition-summary] · [경계별 0.20초 비교][stage-data]

**겹침이 잠시 커지는 동작은 먼 경계로 보내는 성공에서도 반복됐다.** 초기 오른쪽 경계가 가까웠고 결국 왼쪽으로 치운 성공 67개 중 63개는 도착 전에 초기 대비 겹침이 20% 이상 증가했다. 왼쪽이 가까웠던 142개에서는 15개였다. Seed 42 / Scene 0130은 접촉을 유지하며 왼쪽으로 가로지르는 중 초기보다 76.6% 더 겹쳤다가 완전히 빠져나왔다. Seed 42 / Scene 0052는 겹침이 커졌다가 39.8% 개선까지 돌아왔으나 도중에 팔 과속에 걸렸다. 첫 이동이 겹침을 늘리는 패턴은 두 장면에 공통이고, 그 뒤 경계를 넘기까지 동작이 이어졌는지에서 결과가 갈렸다. [성공·실패 접촉과 겹침의 시간 변화][clearance-contact-trace]

Seed 8828 / Scene 0001은 최대 12개 패드가 닿았던 조작에서 토마토 수프 캔이 Access 쪽으로 이동해 겹침이 커졌다. 최고 유효 개선은 0.90%였다. Seed 1273 / Scene 0004는 컵을 감싼 채 주변 물체를 거의 건드리지 않고 96.87%까지 개선했지만, 겹침 105 mm²가 남은 상태에서 더 진행하지 못했다. 앞의 장면은 접촉 이후의 이동 방향에서, 뒤의 장면은 마지막 잔여 겹침을 해소하는 단계에서 문제가 드러난다. [8828 / 0001 프레임][case-8828] · [1273 / 0004 프레임][case-1273]

### 최대 개선 이후의 종료와 판정 조건

실패 114개 Scene에 포함된 314개 에피소드를 조사했다. 표의 행은 Scene에서 달성한 최고 접촉·개선 단계이며, 각 열은 유효 겹침을 가장 작게 만든 에피소드의 종료다. 접촉 후 겹침 절반을 제거한 시도와 최고 개선을 기록한 시도는 같은 Scene에서도 다를 수 있다.

| Scene에서 관측된 접촉·개선 | Scene 수 | 시간 종료 | 팔 과속 | Target 변위·회전 | 특이점·낙하 |
|---|---:|---:|---:|---:|---:|
| Blocker tactile 미검출 | 48 | 39 | 7 | 1 | 1 |
| 접촉 후 초기 겹침 50% 미만 제거 | 37 | 22 | 7 | 8 | 0 |
| 접촉 후 초기 겹침 50% 이상 제거 | 29 | 21 | 5 | 2 | 1 |
| 전체 | 114 | 82 | 19 | 11 | 2 |

**접촉을 형성하지 못한 장면에서도 조작 기회가 관측됐다.** Tactile 미검출 48개 중 45개에서는 같은 에피소드에서 패드 중심이 Blocker OBB의 15 mm 이내로 처음 들어온 뒤에도 유효한 tactile 관측 프레임이 2초 이상 있었다. 이 시간은 최초 접근 이후 유효 프레임 합이며, 손이 가까운 상태로 계속 머문 시간을 뜻하지 않는다. 7078 / 0010에서는 손이 접근하고 Blocker가 약 22 mm 움직였지만 문서의 Blocker tactile 기준은 끝까지 검출되지 않았다. [단계별 Scene 기록][failure-diagnostic-scenes] · [7078 / 0010 Top View][failure-no-tactile]

**방향 선택과 이동 지속에서 차이가 나타났다.** 오른쪽 경계가 가까운 실패 85개 중 접촉이 검출된 47개를 보면, 같은 에피소드의 첫 tactile 위치에서 처음으로 측면 순변위 10 mm에 이른 방향은 왼쪽 40개, 오른쪽 0개였다. 나머지 7개는 해당 거리에 도달하지 않았다. 접촉 후 겹침을 절반 이상 제거한 비율도 오른쪽 경계가 가까운 실패에서 15/47개, 왼쪽이 가까운 실패에서 14/19개였다. 854 / 0007은 주변 물체를 고정하고 Blocker의 초기 회전을 유지한 기하 검사에서 오른쪽 직선 경로만 열려 있었다. 이후 최대 13패드로 접촉한 시도에서 왼쪽으로 보내 최고 83.1%를 제거하고 시간 종료에 이르렀다. 이 결과는 오른쪽 경로가 팔과 손으로도 실행 가능했는지까지 확인하지 않는다. [방향별 Scene 기록][failure-diagnostic-scenes] · [854 / 0007 Top View][failure-right-open]

**팔 과속은 일부 진행 중인 조작을 끊었다.** 재시도 전체에서는 52/114개에서 한 번 이상 팔 과속이 발생했다. 최고 개선을 만든 에피소드가 팔 과속으로 끝난 장면은 19개였고, 이 중 11개는 종료 0.10초 이내에 최고 개선을 기록했다. 42 / 0169는 98.10% 개선을 만들었던 그 프레임에서 손목 속도 한계에 걸렸다. [42 / 0169 Top View][failure-overspeed] · [종료 시점 집계][failure-diagnostic-summary]

**시간 종료와 마지막까지 유효했던 시간은 차이가 컸다.** 유효하게 90% 이상 제거한 16개 중 14개의 최고 개선 에피소드는 시간 종료까지 이어졌다. 기록상 남은 시간의 중앙값은 4.04초였지만, 최고 개선 다음 프레임부터 조건을 연속으로 만족한 시간의 중앙값은 0.16초였다. 그중 6개는 곧바로 선반 범위 또는 주변 물체 초기 점유 조건을 잃었고, 6개는 1초 이상 유효했다. 후자의 7078 / 0000은 91.80% 개선 뒤 3.78초 동안 유효한 상태로 계속 움직였고, 91.64% 개선으로 종료했다. [7078 / 0000 Top View][failure-plateau] · [연속 유효 시간][failure-diagnostic-scenes]

**겹침을 완전히 없앤 뒤 다른 성공 조건에서 막힌 장면은 소수였다.** 상태 기록이 유효한 프레임에서 겹침 0이 관측된 실패는 9개였다. 이 중 4개는 선반 안에서 겹침 0을 기록한 시도가 없었고, 5개는 선반 안에서 겹침을 0으로 만들었지만 같은 에피소드에서 주변 물체가 초기 점유 영역을 이미 벗어났다. 8355 / 0019에서는 주변 컵이 완전히 벗어난 뒤 0.42초가 지나 Blocker의 겹침이 0에 도달했다. Target 보호 조건만 완화했을 때 추가로 통과한 실패 장면은 0개였다. 이는 저장된 같은 궤적을 재판정한 값이다. [8355 / 0019 Top View][failure-footprint] · [판정 조건 비교][failure-diagnostic-summary]

![실패 단계별 종료와 경계 직전의 남은 유효 관측 시간][failure-diagnostic-plot]

![대표 성공과 실패 Scene에서 겹침 개선율과 Blocker 접촉 수가 움직인 방식][case-plot]

## 접촉 개수·유지와 성공의 관계

각 시점 이전에 성공한 Scene을 제외하고, 그 시점까지의 최대 동시 접촉 수가 이후 성공과 함께 변하는지 확인했다. 아래 표에서 0.8, 1.0, 1.2초의 Scene 구성은 각각 다르다.

| 관측 시점 | 0개 | 1–2개 | 3–4개 | 5개 이상 |
|---|---:|---:|---:|---:|
| 0.8초 (319개) | 60.3% (138/229) | 68.2% (30/44) | 78.6% (11/14) | 81.2% (26/32) |
| 1.0초 (283개) | 47.6% (70/147) | 63.2% (36/57) | 66.7% (10/15) | 82.8% (53/64) |
| 1.2초 (244개) | 32.1% (34/106) | 48.8% (20/41) | 68.8% (11/16) | 80.2% (65/81) |

첫 1초 안에 접촉을 만들었던 136개로 제한해도, 동시 접촉 수와 이후 성공의 Spearman 상관은 0.246이었다. 가장 긴 접촉 구간은 −0.123이었다. 첫 접촉부터 0.20초를 관측할 수 있었던 187개에서는 두 상관이 각각 0.324, −0.024였다. 이때 이후 성공과 실패의 가장 긴 연속 접촉 중앙값은 모두 0.20초 전체였으므로, 해당 짧은 구간에서 접촉 지속 시간의 분포는 상한에 모여 있다. 세 패드 이상을 0.10초 유지했는지로 비교했을 때도 1초 시점의 이후 성공률은 80.9%(38/47)와 78.1%(25/32)였다. 이 비교에서 접촉의 양상은 지속 시간 하나보다 동시 접촉 수와 초기 배치를 함께 봤을 때 결과와 더 일관되게 연결됐다. [관측창별 집계와 상관][stage-data] · [접촉 패드가 더 많아도 실패한 장면][touch-cases]

## Blocker 형상별로 다른 결과가 나타났는가

직립 외곽의 방향별 폭 비가 1.05 이하인 둥근 형상군은 142/217개(65.4%), 그 밖의 형상군은 68/107개(63.6%)가 성공했다. 가까운 경계로 나누면 왼쪽이 가까울 때 둥근 형상이 97/112개(86.6%), 다른 형상이 45/59개(76.3%)였다. 오른쪽이 가까우면 각각 45/105개(42.9%)와 23/48개(47.9%)로 순위가 뒤집혔다. 왼쪽과 오른쪽의 차이가 두 형상군에서 공통으로 관측됐다. 손잡이 머그는 접촉한 19개 중 9개(47.4%)가 성공했으며, 접촉한 둥근 형상은 181개 중 142개(78.5%)였다. 머그는 두 종류의 물체와 21개 Scene에 한정된다. 이 비교에서는 손잡이 유무와 함께 크기, 초기 자세 및 주변 배치도 변한다. [형상·초기 배치·접촉 집계][stage-data]

![접촉 개수·연속 유지와 형상별 성공률][touch-plot]

## 첫 도착 이후에 배치가 안정됐는가

최초 확보에서 평가를 끝내면 이후 동작은 이동·보존 지표에 들어가지 않는다. 첫 도착 후 1초를 같은 에피소드에서 추적하니 210개 중 **127개가 조건을 유지했고, 47개는 조건을 잃었으며, 36개는 결과를 확인하기 전에 관측이 끝났다.** 조건 위반은 선반 XY 경계 24개, 다른 물체의 초기 점유 영역 완전 이탈 12개에 많이 집중됐다. Access 재진입은 3개였고, 첫 위반 조건은 한 장면에서 중복될 수 있다. 관측이 먼저 끝난 36개 중 33개에서 팔 과속이 기록됐다. 같은 방식으로 2초를 보면 100개가 유지했고, 71개에서 위반을 관측했으며, 39개는 관측이 먼저 끝났다. [도착 후 유지 그래프][condition-plot] · [1초 후속 상태 기록][hold-detail]

조건을 유지한 127개 안에서도 첫 도착점에서 Blocker가 벗어난 최대 XY 거리의 중앙값은 **67.1 mm**였다. 118개에서는 1초 시점에 Blocker tactile이 검출됐다. 이 127개 중 도착 후 최대 XY 변위 5 mm 이하와 1초 시점 tactile 미검출을 함께 만족한 사례는 없었다. 최초 확보는 통로를 만들었다는 증거이고, 그 통로를 유지하면서 Blocker를 안정적으로 놓았는지는 도착 이후의 변위와 접촉에서 따로 확인해야 한다. [1초 후속 상태 장면별 기록][hold-detail]

**도착 프레임의 보존 지표가 이후 영향을 얼마나 놓치는지도 같은 Scene에서 확인했다.** 도착 후 1초를 모두 기록한 168개에서 초기 위치 대비 가장 크게 움직인 주변 물체의 누적 최대 변위 중앙값은 도착까지 **19.90 mm**였고, 도착 후 1초까지 포함하면 **47.14 mm**였다. 두 최대치 차이가 10 mm 이상인 Scene은 95개였다. Target의 최대 변위 중앙값은 같은 비교에서 약 **0.20 mm**로 비슷했다. Seed 7078 / Scene 0007에서는 성공 f50에 머그가 4.9 mm 움직였고, 같은 방향의 조작이 이어진 f55에는 머그 34.9 mm와 크래커 상자 6.1 mm가 움직였다. 또 Target 변위가 컸던 장면 중에는 손끝이 먼저 Target 가까이 들어간 사례와, 도착 후 Blocker가 주변 컵을 거쳐 Target을 민 사례가 각각 있었다. 이 둘은 가능성을 보여 주는 개별 사례이며 Target 접촉 원인의 전체 비율은 기록에서 식별할 수 없다. [도착 전후 짝지은 비교][post-paired] · [성공 직후 추가 이동 사례][contact-after] · [Target 이동 영상 비교][target-direct] · [Target 연쇄 이동 영상 비교][target-chain]

도착 전후를 각각 1초씩 같은 길이로 비교할 수 있는 114개에서는, 각 구간의 시작 위치를 기준으로 주변 물체 평균 변위 중앙값이 **1.80 mm에서 2.02 mm**로 바뀌었다. 전후 1초의 변위 규모가 비슷했고, 확보 이후의 이동이 누적 최대치에 추가됐음을 보여준다. [동일 길이 구간의 짝지은 비교][post-paired]

![성공 시간 차이, 경로 초과 거리, 도착 후 추가 주변 변위의 구성][component-plot]

## 평가 해석의 범위

주변 물체가 초기 점유 영역에서 완전히 벗어나는 조건만 풀면 성공은 210개에서 215개로 늘었다. Seed 8355 / Scene 0019에서는 주변 컵이 먼저 자리를 벗어난 뒤 Blocker가 Access 밖으로 나갔다. 이는 면적 개선과 배치 보존이 갈리는 실제 사례다. 선반 포함 조건의 수직 범위에만 USD에서 복원한 충돌 형상을 넣으면 3개가 추가로 통과했다. 예를 들어 Seed 854 / Scene 0005의 겹침이 0일 때 컵 OBB 하단은 1043.7 mm였고, 복원한 충돌 형상의 하단은 1049.7 mm였다. 이런 변화는 각각 주변 배치를 보존하는 기준과 기울어진 물체를 평가하는 기하 근사의 영향을 보여준다. [8355 / 0019 프레임][case-8355] · [854 / 0005 프레임][case-854]

녹화에는 같은 체크포인트를 서로 다른 singularity 처리 설정으로 재생한 두 그룹이 섞여 있다. 종료를 사용한 그룹은 75/115, 모션 페널티를 사용한 그룹은 135/209가 성공했고 양쪽에서 방향 차이가 나타났다. 장면을 짝지어 바꾼 비교가 아니므로, 이 결과로 설정 변경의 효과를 분리하기는 어렵다. 현재 자료가 직접 보여주는 것은 배치에 따라 다른 방향을 선택하는 능력, 접촉을 실제 Clearance 개선으로 연결하는 능력, 최초 확보 후 조작을 종료하는 능력 사이에 각각 차이가 있다는 점이다. [장면 조건과 평가 결과][comparisons]

## Singularity 종료가 켜진 원본만 사용한 비교

Singularity 종료가 활성화된 첫 6회 녹화에서 물리 품질 제외를 반영한 115개 Scene을 집계했다. 이 중 75개가 성공했다. 아래에서 이동·접촉 지표는 성공을 만든 에피소드의 리셋부터 첫 유효 확보까지 측정했고, 확보 시간은 Scene 시작부터 재시도를 포함한다. 두 집계는 Scene 구성이 다르다.

| 지표 | 전체 원본 | Singularity 종료 활성 원본 |
|---|---:|---:|
| 성공 | 210/324 (64.81%) | 75/115 (65.22%) |
| 첫 유효 확보 시간 중앙값 | 1.31 s | 1.38 s |
| Blocker 누적 XY 경로 중앙값 | 70.76 mm | 71.54 mm |
| 실제/참조 경로 비율 중앙값 | 1.64배 (150개) | 1.66배 (47개) |
| 최대 동시 tactile 접촉 중앙값 | 7패드 | 8패드 |
| 3패드 이상 0.10초 연속 접촉 | 189/210 (90.0%) | 69/75 (92.0%) |
| 연속 tactile 개입 구간의 양의 겹침 감소량, Scene 평균 | 92.5% | 91.6% |
| Target 도착 순변위 중앙값 | 0.19 mm | 0.17 mm |
| 주변 물체 도착 시 평균 순변위 중앙값 | 1.57 mm | 2.08 mm |
| 최초 확보까지 개별 주변 물체 최대 변위 중앙값 | 19.15 mm | 23.55 mm |
| 왼쪽으로 보낸 성공 Scene | 209/210 | 75/75 |
| 최초 확보 후 1초 유지 / 위반 / 그 전에 관측 종료 | 127 / 47 / 36 | 46 / 17 / 12 |
| 실패의 최대 유효 겹침 제거율 중앙값 | 22.67% | 46.43% |

**방향과 완료 이후의 관측은 이 하위집단에서도 유지됐다.** 종료 활성 장면에서 가까운 경계가 왼쪽이면 50/60개(83.3%), 오른쪽이면 25/55개(45.5%)가 성공했다. 첫 확보 1초 뒤까지 조건 유지 또는 위반 여부를 판단할 수 있었던 장면에서 유지율은 전체 127/174와 종료 활성 46/63으로 둘 다 73.0%였다. 유지한 46개 중 43개에는 tactile 신호가 남았고, Blocker의 도착점 대비 최대 추가 변위 중앙값은 64.2 mm였다. 1초 전체를 관측한 60개에서는 도착 전·후 동일 장면의 개별 주변 물체 누적 최대 변위 중앙값이 25.15 mm에서 49.34 mm로 높아졌다. [설정별 재집계][playback-config-metrics]

**주변 물체 교란은 더 큰 편이었고, 실패 장면의 진행 수준도 달랐다.** 종료 활성 성공 75개에 포함된 주변 물체 중 10 mm 이상 움직인 125개(125/1,314)의 이동 거리가 총 주변 물체 경로의 81.3%였다. 최대 변위 50 mm 이상인 주변 물체는 17개였고 그중 10개가 자기 이동의 과반을 접근 중에 했다. 실패 40개의 접촉·개선 단계는 tactile 미검출 9개, 접촉 후 겹침 절반 미만 제거 16개, 접촉 후 절반 이상 제거 15개였다. 실패 중 겹침 90% 이상을 제거한 비율은 10/40개(25.0%)로 전체의 16/114개(14.0%)보다 높았다. 이 차이는 재생 설정에 따라 표본을 고른 결과이며, 동일 배치에서 singularity 종료 조건만 바꾼 효과는 별도의 비교가 필요하다. [설정별 지표와 분모][playback-config-metrics]

## 재계산

```bash
archive=test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview
python src/contact_manipulation_symmetric/scripts/analyze_multiview_conditions.py \
  --recordings "$archive" --plots
python src/contact_manipulation_symmetric/scripts/analyze_multiview_contact_phases.py \
  --recordings "$archive" --plot
python src/contact_manipulation_symmetric/scripts/analyze_multiview_stages.py \
  --recordings "$archive" --plot
python src/contact_manipulation_symmetric/scripts/analyze_multiview_displacement_phases.py \
  --recordings "$archive" --plot
python src/contact_manipulation_symmetric/scripts/analyze_multiview_neighbor_locations.py \
  --recordings "$archive"
python src/contact_manipulation_symmetric/scripts/analyze_multiview_failures.py \
  --recordings "$archive" --plot
python src/contact_manipulation_symmetric/scripts/summarize_multiview_playback_configs.py \
  --recordings "$archive"
```

저장된 HDF5와 최종 판정에서 조건별 요약, Scene별 지표, 주변 물체 변위 사건, 시간·경로 구성과 집계 그래프를 갱신한다. 사례 영상 비교와 별도의 짝지은 관측 상세 파일도 분석 근거로 함께 보관하였다. 결과는 `evaluation_discussion`에 저장한다.

[baseline]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_metrics_qc_latest/report.md
[scenes]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_metrics_qc_latest/scenes.csv
[condition-plot]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/condition_sensitivity.png
[direction-plot]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/direction_efficiency_preservation.png
[case-plot]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/case_timelines.png
[condition-summary]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/condition_summary.json
[comparisons]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/scene_comparisons.csv
[side-examples]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/examples/side_selection.jpg
[two-sides]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/examples/two_sided_reference_paths.jsonl
[hold-detail]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/post_arrival_one_second.json
[failure-detail]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/failure_attempts.json
[case-1273]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/examples/seed_1273_scene_0004.jpg
[case-169]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/examples/seed_42_scene_0169.jpg
[case-8828]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/examples/seed_8828_scene_0001.jpg
[case-8355]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/examples/seed_8355_scene_0019.jpg
[case-854]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/examples/seed_854_scene_0005.jpg
[contact-summary]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/contact_phase_summary.json
[contact-events]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/contact_phase_events.csv
[contact-plot]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/contact_phase_comparison.png
[contact-approach]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/examples/contact_phase_8355_19.jpg
[contact-transport]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/examples/contact_phase_42_30.jpg
[contact-after]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/examples/contact_phase_7078_7.jpg
[component-plot]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/metric_components.png
[metric-components-data]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/scene_metric_components.csv
[post-paired]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/post_arrival_paired_motion.json
[target-direct]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/examples/target_source_42_123.jpg
[target-chain]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/examples/target_source_42_55.jpg
[clearance-contact-trace]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/clearance_contact_trace_examples.png
[stage-data]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/stage_summary.json
[stage-scenes]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/stage_scene_comparisons.csv
[touch-plot]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/manuscript_figures/contact_and_shape.png
[touch-cases]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/examples/contact_count_counterexamples.jpg
[dist-objects]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/displacement_phase_objects.csv
[neighbor-position]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/neighbor_locations_50mm/neighbor_initial_location_distribution.png
[neighbor-window]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/neighbor_locations_50mm/neighbor_location_by_observation_window.png
[neighbor-samples]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/neighbor_locations_50mm/neighbor_locations.csv
[neighbor-spatial]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/neighbor_locations_50mm/spatial_summary.csv
[neighbor-distance]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/neighbor_locations_50mm/success_neighbor_initial_distance.png
[neighbor-distance-bands]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/neighbor_locations_50mm/success_neighbor_distance_bands.csv
[neighbor-max-displacement-pdf]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/manuscript_figures/neighbor_maximum_displacement_distribution.pdf
[neighbor-max-displacement-csv]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/manuscript_figures/neighbor_maximum_displacement_bins.csv
[neighbor-mean-circle]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/neighbor_locations_50mm/seed_854_scene_0013_mean_distance_circle.png
[neighbor-mean-circle-gallery]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/neighbor_locations_50mm/success_31_scenes_mean_distance_circle.png
[neighbor-disturbance-events]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/neighbor_locations_50mm/neighbor_disturbance_events.csv
[neighbor-disturbance-figure]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/neighbor_locations_50mm/neighbor_disturbance_timing_examples.png
[neighbor-boundary-figure]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/neighbor_locations_50mm/boundary_disturbance_examples.png
[right-avoidance-csv]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/neighbor_locations_50mm/right_reference_neighbor_clearances.csv
[right-avoidance-figure]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/neighbor_locations_50mm/right_reference_neighbor_avoidance.png
[dist-summary]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/displacement_phase_summary.json
[dist-plot]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/manuscript_figures/displacement_by_phase.png
[dist-examples]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/examples/success_neighbor_onset_comparison.jpg
[failure-diagnostic-scenes]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/failure_diagnostics_by_scene.csv
[failure-diagnostic-summary]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/failure_diagnostics_summary.json
[failure-diagnostic-plot]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/manuscript_figures/failure_stage_diagnostics.png
[failure-no-tactile]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/model_88700-1796807484391538939/scene_0010/shelf_top.mp4
[failure-right-open]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/model_88700-1796812727510132392/scene_0007/shelf_top.mp4
[failure-overspeed]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/model_88700-1796822545955583245/scene_0169/shelf_top.mp4
[failure-plateau]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/model_88700-1796807484391538939/scene_0000/shelf_top.mp4
[failure-footprint]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/model_88700-1796806225058877130/scene_0019/shelf_top.mp4
[playback-config-metrics]: ../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/playback_config_metrics.json
