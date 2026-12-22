# Symmetric 학습용 로컬 USD

2026-12-22에 가져온 장면 파일이다. [학습·재생 명령](../src/contact_manipulation_symmetric/README.md#로컬-usd로-학습과-재생)에 `--local_asset`을 붙여 사용한다.

| 경로 | 내용 |
|---|---|
| [Library/Shelf/Arena](Library/Shelf/Arena/) | 선반과 종이·목재 재질 |
| [Library/Shelf/Objects](Library/Shelf/Objects/) | 병·캔 각 1종, 컵·머그 각 2종과 물체별 `source/` 하위 파일 |
| [NVIDIA/Assets/Isaac/5.0/Isaac/Robots](NVIDIA/Assets/Isaac/5.0/Isaac/Robots/) | UR5e의 로봇·물리·센서 레이어와 선택형 Robotiq 그리퍼 |
| [NVIDIA/Assets/Isaac/5.1/Isaac/Props](NVIDIA/Assets/Isaac/5.1/Isaac/Props/) | YCB 4종의 물리·형상·텍스처와 좌표축 표시 모델 |
| [NVIDIA/Assets/Isaac/5.1/Isaac/Environments](NVIDIA/Assets/Isaac/5.1/Isaac/Environments/) | 기본 바닥과 격자 텍스처 |

[manifest.json](manifest.json)의 `roots`는 학습 설정의 서로 다른 진입 파일 14개다.
`files`에는 의존 파일을 포함한 77개 파일의 출처와 로컬 SHA-256이 있다. 이 중 72개는 Nucleus, 바닥·좌표축과 격자 텍스처 5개는 Isaac Lab에서 사용하던 NVIDIA 공개 저장소에서 가져왔다.
선반 물체의 기존 다운로드 디렉터리를 짧게 정리하고 Robotiq 부품의 원격 참조를 상대 경로로 변경했다. 이때 변경된 레이어에는 `source_sha256`도 기록했다.

학습에 장착하는 손은 기존 [ROAS URDF](../assets/robots/Roas_provided_inspire_urdf/)를 사용한다. OmniPBR과 OmniUe4 등의 기본 셰이더는 Isaac Sim 설치본에서 제공한다.
다른 컴퓨터로 옮길 때는 `USD/` 전체를 함께 복사한다. 파일 경로는 저장소 위치를 기준으로 결정된다.

저장소 루트에서 다음 명령으로 파일 무결성을 검사할 수 있다. OpenUSD의 `pxr` 모듈을 불러올 수 있는 Python에서는 하위 참조와 장면 구성도 검사한다.

```bash
python src/contact_manipulation_symmetric/tests/test_local_usd_assets.py -v
```
