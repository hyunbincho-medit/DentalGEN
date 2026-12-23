# 두 메시의 Chamfer Distance와 Hausdorff Distance

Python 3과 NumPy가 필요하다. SciPy가 설치되어 있으면 정확한 최근접 이웃 검색에 cKDTree를 사용한다. NumPy만 있으면 양쪽 점을 블록으로 나눠 전수 검색한다. 이 경우 계산 시간은 두 점 개수의 곱에 비례한다.

저장소 루트에서 실행한다. 두 파일 모두 같은 좌표계에 정렬된 **mm 단위**여야 한다. 정규화 좌표는 원래 위치와 배율을 복원한 뒤 입력한다. 자동 정합이나 단위 변환은 수행하지 않는다.

```bash
python3 -B eval_independent/metrics.py predicted.obj reference.stl
python3 -B -m unittest -v eval_independent.test_metrics
```

OBJ는 v의 첫 세 좌표와 f의 정점 인덱스를 읽는다. 삼각형과 다각형, 음수 상대 인덱스, 슬래시 표기를 지원한다. STL은 바이너리 형식을 지원한다. 출력은 JSON 객체이며 `chamfer_mm`와 `hausdorff_mm`에 각각 mm 값을 담는다. Python에서는 `from eval_independent.metrics import distances_mm`로 가져와 면에 속한 두 정점 배열(N×3, M×3)을 전달할 수 있다.

## 정의와 가정

[논문](../docs/DentalGEN.pdf) Results의 Morphology analysis는 CD를 두 점군의 양방향 평균 거리, HD를 최대 거리로 설명한다. Table 1은 두 지표를 mm로 보고한다. Methods의 Implementation details는 여러 사례의 신뢰구간 산출 절차를 설명한다. 이 도구는 한 쌍을 계산한다.

점군 생성법과 세부 수식이 명시되지 않아 다음 규칙을 채택했다.

- 각 메시에서 면이 참조하는 정점 중 좌표가 정확히 일치하는 중복을 제거해 A, B를 만든다. 각 고유 정점의 가중치는 같다. 표면을 다르게 분할하면 동일한 형상에도 양의 거리가 나올 수 있다.
- 각 점에서 상대 점군까지의 최소 유클리드 거리를 사용한다. 제곱근을 취한 뒤 집계하므로 단위는 mm다.
- CD는 점 개수가 달라도 각 방향에 ½씩 가중한다. HD는 양방향 최근접 거리 전체의 최댓값이다. 고립된 이상점도 포함한다.

```text
d(a, B) = min_{b ∈ B} ||a − b||₂
CD = (mean_{a ∈ A} d(a, B) + mean_{b ∈ B} d(b, A)) / 2
HD = max(max_{a ∈ A} d(a, B), max_{b ∈ B} d(b, A))
```

## 합성 검증

| 입력 | CD (mm) | HD (mm) |
|---|---:|---:|
| 동일한 구 메시 | 0 | 0 |
| 같은 방향으로 정점을 배치한 반지름 2와 2.75 mm의 동심구 | 0.75 | 0.75 |
| 같은 사각형을 법선 방향으로 2.5 mm 이동한 OBJ와 바이너리 STL | 2.5 | 2.5 |
| 삼각형에 한 정점에서 수직으로 4 mm 떨어진 점과 면을 추가 | 0.5 | 4 |

마지막 사례의 방향별 평균은 0과 4/4 mm다. 입력 순서를 바꿔도 같은 결과가 나오는지 검사한다. 테스트는 임시 폴더에 합성 파일만 만들며 빈 메시, 잘못된 인덱스, 비유한 좌표의 거부도 확인한다.
