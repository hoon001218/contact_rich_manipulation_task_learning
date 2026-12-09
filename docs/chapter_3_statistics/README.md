# 제3장 재배치 평가 통계

[장면별 값](scene_metrics.csv)은 기존 `model_88700.pt` 평가에서 성공한 210개 Scene을 한 행씩 담는다. [요약 통계](summary_statistics.csv)는 본문과 표에 쓸 유효 표본 수, 평균, 표본분산을 담는다. 두 파일은 UTF-8 CSV다. 장면별 값에는 표시용 반올림을 적용하지 않았다.

| 사용 위치 | 장면별 열 | 표본 선택 |
|---|---|---|
| 3.2절 | `scene_arrival_time_s`, `blocker_path_mm` | 성공 210개 |
| 표 3-2 | `target_end_mm`, `target_path_mm`, `neighbor_mean_end_mm`, `neighbor_mean_path_mm` | 성공 210개 |
| 표 3-3 및 그림 3-2(a) | `blocker_path_mm` | `near_side`가 `left`인 142개와 `right`인 68개 |
| 3.4절 및 그림 3-2(b) | `path_ratio`, `actual_minus_reference_mm` | 유효 참조 경로 150개. `reference_direction_group`이 `matched`인 106개와 `mismatched`인 44개 |
| 3.5절 | `held_1_s_peak_blocker_mm` | `hold_1_s`가 `held`인 127개 |

`scene_id`는 원본 녹화 폴더와 Scene 번호를 합친 고유 식별자다. `episode`는 최초 확보를 만든 에피소드다. `near_side`는 초기 Blocker에 더 가까운 Access 경계이며, `reference_direction_group`은 실제 이탈 방향과 참조 경로의 이탈 방향을 비교한 결과다.

최초 확보 시간은 Scene 시작부터 측정하여 앞선 재시도를 포함한다. 최초 확보까지의 물체 순변위와 누적 경로는 성공한 에피소드의 리셋 중심을 시작점으로 사용한다. 주변 물체의 순변위와 누적 거리 각각은 장면 안에서 물체별 평균을 낸 뒤 모든 장면에 같은 가중치를 준다.

경로 길이 비율과 차이는 장면마다 `blocker_path_mm / reference_mm`과 `blocker_path_mm - reference_mm`으로 계산했다. 유효 참조 경로가 없는 60개 장면의 참조 비교 칸은 공란이다. 유지 조건을 잃은 47개와 1초 전에 관측이 끝난 36개의 `held_1_s_peak_blocker_mm`도 공란이다.

`summary_statistics.csv`의 `sample_variance`는 평균과의 편차 제곱합을 유효 표본 수에서 1을 뺀 값으로 나눈 값이다. 시간과 거리의 분산 단위는 각각 s²와 mm²이며, 경로 비율의 분산은 무차원 비율의 제곱으로 표시했다.

원자료는 `evaluation_discussion`에 저장된 두 CSV이며, `recording`과 `scene`을 키로 연결했다. [장면 비교 CSV](../../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/scene_comparisons.csv) · [물체별 이동 CSV](../../test_logs/base_computer/contact_manipulation_symmetric/2026-11-19_18-49-12/videos/multiview/evaluation_discussion/displacement_phase_objects.csv)
