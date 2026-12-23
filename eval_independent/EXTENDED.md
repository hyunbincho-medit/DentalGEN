# 정점·표면 거리 비교와 사례 집계

[metrics_extended.py](metrics_extended.py)는 기존 [metrics.py](metrics.py)의 정점 로더와 양방향 거리 함수를 재사용한다. 정렬된 mm 좌표의 OBJ(삼각형 또는 평면 볼록 다각형)와 바이너리 STL을 받는다. Python 3과 NumPy가 필요하고 SciPy가 있으면 최근접 검색에 사용한다.

```bash
python3 -B -m eval_independent.metrics_extended predicted.obj reference.stl --samples 4096 --seed 0
python3 -B -m eval_independent.metrics_extended cases.csv --samples 4096 --seed 0
python3 -B -m unittest -v eval_independent.test_metrics eval_independent.test_extended
```

## 방법과 해석

- vertex는 각 메시의 면에 쓰인 고유 정점을 사용한다. surface는 삼각형 면적에 비례해 복원추출한 뒤 각 삼각형에서 균일한 점을 뽑는다. 단위 정사각형에서 균일하게 뽑은 두 수의 합이 1을 넘으면 두 수를 각각 1에서 뺀다. 이 두 값을 삼각형의 두 변에 대한 계수로 쓴다. 면적 0인 면의 확률은 0이며 전체 면적이 0이면 오류를 낸다.
- 두 방법 모두 [기존 정의](README.md)에 따라 방향별 유클리드 최근접 거리 평균의 산술평균을 CD로, 양쪽 최댓값을 HD로 쓴다. 표면 방식은 유한 점군 근사라서 작은 돌출부가 빠질 수 있다. 이를 연속 표면의 정확한 HD로 해석할 수 없다.
- 각 사례에 같은 시드를 설정하고 예측, 정답 순으로 독립 표본을 뽑는다. 기본값은 메시당 4,096점, 시드 0이다. 동일 표면도 표본 위치 차이로 양의 오차가 생긴다. 입력 순서를 바꾸면 난수가 할당되는 메시가 달라질 수 있다. 논문은 표본 수와 표면 추출 규칙을 명시하지 않았다.

## 합성 메시 비교

1×1 mm 정사각형을 사용했다. 메시당 1,024점, 시드 0에서 측정한 mm 값이다.

| 비교 | 정점 CD | 정점 HD | 표면 CD | 표면 HD |
|---|---:|---:|---:|---:|
| 같은 사각형 | 0 | 0 | 0.015769 | 0.077063 |
| 같은 면을 중심점으로 4분할 | 0.070711 | 0.707107 | 0.016151 | 0.054681 |
| 법선 방향 2 mm 이동 | 2 | 2 | 2.000080 | 2.001484 |

중심점을 추가하면 새 점에서 기존 꼭짓점까지 거리가 √0.5 mm가 된다. 표면 방식에서는 분할 차이의 영향이 줄었다. [테스트](test_extended.py)는 면적비 1대 4인 두 삼각형의 표본 비율과 무게중심, 평행이동, 분할 변경, 집계와 신뢰구간도 검사한다.

## 사례 CSV와 신뢰구간

각 행은 고유 case_id가 있는 한 사례다. 경로는 CSV가 위치한 디렉터리를 기준으로 해석한다. source는 출처를 나타내는 문자열이고 fdi는 영구치 두 자리 번호다.

```csv
case_id,source,fdi,predicted,reference
example1,natural,11,a.obj,b.obj
example2,technician,36,c.stl,d.stl
```

JSON의 cases에는 개별 점수가, summary에는 전체(group이 빈 객체), 출처, FDI 번호, 치아 종류, 출처×FDI, 출처×치아 종류별 n과 평균 및 95% 신뢰구간이 담긴다. FDI 끝자리 1–2는 절치, 3은 견치, 4–5는 소구치, 6–8은 대구치다. 전체 평균은 모든 사례를 동일 가중한다.

[논문](../docs/DentalGEN.pdf) Methods의 Implementation details에 따라 출처별로 사례 n개를 복원추출해 평균을 계산하고 1,000회 반복한 평균의 2.5, 97.5 백분위를 사용한다. 같은 절차를 전체와 각 하위 그룹에도 적용했다. 전체는 통합 사례에서 추출한다. 네 지표는 각 반복에서 같은 행 인덱스를 쓴다. 표면 점군은 사례당 한 번 계산하므로 구간은 사례 간 변동을 반영한다. n=1이면 구간 양끝이 관측값과 같다.
