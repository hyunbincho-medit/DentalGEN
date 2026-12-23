# DentalGEN Methods와 공개 코드 대조

[논문](../DentalGEN.pdf)의 Methods, Fig. 9, 식 (1)–(8)을 기준으로 `render/`, `preprocess/`, `occlusal_diffusion/`, `surrounding_diffusion/`의 소스와 설정을 정적으로 검토했다. 아래 경로는 저장소 루트 기준이다. ‘미확인’은 이 범위에서 근거를 찾지 못했다는 뜻이다. 외부 가중치, 데이터 로더 내부의 조건 조합, 실제 학습 실행 인자는 검증 범위 밖이다.

두 확산 모델의 핵심 연산과 이전 시점의 점군 누적은 확인된다. **논문의 완성 크라운까지 재현하려면** 마진 조건을 만드는 과정, 생성 결과를 다음 시점에 넘기는 루프, 외면 메시 복원과 내면 접합이 더 필요하다.

## 논문과 구현의 차이

### 전처리와 시점 설정

| Methods 근거 | 공개 코드에서 확인한 동작 | 재현 시 영향 |
|---|---|---|
| Data preprocess protocol, Fig. 9a–b. 크라운·주변 치아·finish line을 [−1, 1] 상자에 정규화 | `render/blender_script.py:293–304,426–446`은 six_teeth와 렌더 대상을 함께 불러와 최장 변의 역수를 곱하고 중심을 원점으로 옮긴다. 통상 최장 축 범위는 [−0.5, 0.5]다. | 논문의 상자를 꽉 채우는 해석과 배율이 2배 다르다. 단순 포함 조건이면 양립한다. 저장하는 카메라 메타데이터에는 원본 배율과 중심이 없다(492–495행). mm 복원에는 별도 변환이 필요하다. |
| 교합면 고도 90°, 방위각 0°, 주변 고도 40°에 균등한 6시점, 대합치 −90° 한 시점 | `render/blender_script.py:334–401`은 하악에서 +90°/+40°/−90°, 상악에서 부호를 뒤집는다. 주변 방위각은 0°부터 300°까지 60° 간격이고 극점 방위각은 90°다. | 시점 수와 간격이 일치한다. 상하악 좌표 관례를 고려해야 하며 극점의 방위각 수치만으로 시선 차이를 단정하기 어렵다. |
| Implementation details. 교합면에서 인접치와 마진을 한 RGBD로 합친다. | `render/teeth_batch_render_win.py:27–28,61–80`은 adjacent와 margin을 따로 처리한다. margin에는 crown PLY를 넘기고 `render/blender_script.py:436–443`은 곡선 변환과 bevel을 적용한다. `occlusal_diffusion/train_occlusal.py:810–814`는 이미 합쳐진 adjacent_margin RGB와 깊이를 읽는다. | 별도 지정한 finish line과 렌더된 곡선의 동일성, 인접치와의 깊이 합성 절차를 확인할 수 없다. |

### 다중 시점 집계와 워핑

- **식 (5)–(6), Fig. 9d.** 논문은 이전 생성 RGBD 전체와 목표 finish line 점을 합쳐 다음 뷰에 투영한다. `preprocess/rgbd_warp.py:63–124,145–203`은 디스크의 crown RGBD를 순서대로 역투영하고 `whole_pcd`에 누적한다. 같은 픽셀에서는 최소 깊이를 남긴다. 누적 루프에 별도 마진 점을 추가하는 연산은 없다. Implementation details가 설명하는 워프와 마진의 RGBD 합성도 이 스크립트에서 확인되지 않는다.
- **렌더 출력과 워프 입력.** `render/blender_script.py:114–116,404–411,492–495`에서 crown은 512² 7시점과 `meta-fix-7.pkl`을 만든다. `preprocess/rgbd_warp.py:101–114,149–181`은 첫 crown에 별도 `meta-fix-1.pkl`을 요구하고 이후 7시점용 내부행렬로 128²에 투영한다. 좌표를 경계로 잘라내므로 512용 내부행렬을 그대로 쓰면 경계에 점이 몰릴 수 있다. 해당 해상도에 맞춘 별도 렌더 또는 보정 단계가 필요하다.
- **깊이 배경값.** 렌더는 [0.3, 2.1]을 [0, 1]로 매핑하고 16비트 PNG를 만든다(`render/blender_script.py:48–72`, `render/teeth_batch_render_win.py:31–49`). 워프는 1을 배경으로 보고 첫 뷰 3회, 후속 뷰 1회 침식한다(`preprocess/rgbd_warp.py:72–82,127–134,166–175`). `occlusal_diffusion/occlusal_inference.py:97–111`은 제거한 배경 깊이를 0으로 저장한다. 이 출력을 그대로 역투영하면 배경이 깊이 0.3의 유효점으로 들어갈 수 있다. 논문은 이 값의 변환 규칙을 명시하지 않는다.

### 모델 구조와 학습 설정

| 항목 | Methods 및 Implementation details | 공개 코드와 판정 |
|---|---|---|
| 교합면 조건, 식 (7) | 인접치와 마진을 합친 잠재 4채널, 대합치 4채널, 잡음이 섞인 대상 4채널. CLIP으로 위치 제어 | `occlusal_diffusion/train_occlusal.py:609–625,963–1015`는 기존 4채널 가중치를 복사하고 나머지 8채널을 0으로 초기화한다. 세 잠재를 연결하고 텍스트 임베딩을 U-Net에 전달한다. 추론 프롬프트는 tooth와 치아 번호다(`occlusal_inference.py:86–96`). 기본 구조가 일치한다. ε 예측 MSE 외에 velocity 예측과 SNR 가중 옵션도 있다. |
| VAE 및 LDM3D | VAE 입출력 3→4 확장, 512²×4 입력, 32²×4 잠재, 디코더 복원도 32²×4로 기재 | `occlusal_diffusion/train_occlusal.py:599–610,637–638`은 사전학습 VAE와 CLIP을 불러와 고정한다. VAE 확장 과정은 미확인이다. `ConLDM3DPipeline.py:152,487,607–608,708`은 설정에서 배율을 유도하고 VAE로 디코딩한다. 논문 내 입력과 복원 크기가 다르며 실제 잠재 크기는 체크포인트 설정에 의존한다. |
| 교합면 최적화 | Adam, 4×10⁻⁵, 배치 32, 180k회, EMA, A100 2대 | `occlusal_diffusion/train_occlusal.py:333–356,395,416,715–721,861–865,911,1047`은 AdamW(기본 감쇠 0.01), 기본 10⁻⁴, 장치당 16, 100 epoch, EMA 선택식이다. 2장·누적 1이면 전체 배치 32가 된다. 스텝과 학습률은 인자로 변경 가능하다. 추론은 unet_ema와 ldm3d-4c를 지정한다(occlusal_inference.py 41–49행). |
| 주변 모델, 식 (8) | 픽셀 공간에서 워프+마진, 인접치, 잡음 RGBD를 각 4채널로 입력하고 4채널 잡음을 예측 | `surrounding_diffusion/models/network.py:64,88–105,120–127`은 조건과 잡음 영상을 연결하고 잡음 손실을 계산한다. `config/warp_rgbd_adj.json:80–131`은 128², 12→4, MSE로 부합한다. `config/warp_rgbd_img2img.json:83–100`은 224², 8→4인 별도 설정이다. `models/model.py:61`은 준비된 cond_image를 받으므로 12채널만으로 마진 포함 여부를 확정할 수 없다. |
| 주변 최적화 | Adam, 5×10⁻⁵, 배치 48, 450k회, EMA, A100 2대 | `surrounding_diffusion/config/warp_rgbd_adj.json:3,28,64–74,128–134`은 GPU 1개, 장치당 128, EMA 0.9999, n_iter 10⁸이다. Adam과 학습률은 일치한다. `models/model.py:40,124–139,153–164`에서는 배치 크기만큼 iter가 늘고 검증에서도 증가한다. `core/base_model.py:39`의 한도를 최적화 횟수와 직접 비교할 수 없다. 검증 복원 호출은 netG를 사용한다. |

설정 파일은 실행 예시로 해석했다. 특히 `surrounding_diffusion/run.py:67–70`의 기본 설정명은 colorization_mirflickr25k.json이며 두 warp 설정은 직접 지정해야 한다. 기본값 차이로 논문의 실제 학습 조건을 판정할 수 없다.

## 논문에 기술되었으나 검토 범위에서 찾지 못한 단계

| 논문 위치 | 미확인 단계와 확인 근거 |
|---|---|
| Data preprocess protocol | 사전학습 치아 분할, 자연치 경계 추출과 기공사 마진 처리, 샘플 구성 및 품질 선별. 배치 렌더는 이미 분리된 PLY를 받는다. 치과의사와 기공사의 이중 검수는 사람의 절차다. |
| 식 (5)–(6), Fig. 9c–e | 교합면 생성부터 주변 6회 생성까지 각 예측을 다시 집계하는 추론 루프와 최종 외면 메시·텍스처 복원. 워프 파일 저장과 `models/network.py:88–105`의 단일 뷰 역확산은 각각 확인된다. 역확산의 시간 반복은 카메라 시점 반복과 구분된다. |
| Inner surface generation and complete crown reconstruction, Fig. 9f | 지대치 또는 어버트먼트 법선 방향으로 사용자 지정 접착층 두께만큼 오프셋, 마진과 함께 B-spline 내면 피팅, 외면과 봉합. Blender의 margin 곡선 변환은 렌더용이다. |
| Competing models | 동일 조건의 Dental-GAN, DCPR-GAN의 연결면 보간, 3D-Dental-GAN의 복셀 생성·marching cubes 비교 실험. |
| Implementation details 및 Results의 Morphology analysis | 메시의 mm 좌표 복원, 점군 CD·HD, 두 도메인별 복원추출 1,000회와 2.5·97.5 백분위 신뢰구간. `occlusal_diffusion/occlusal_inference.py:110–124`는 RGB·깊이 L1과 깊이 MSE, `surrounding_diffusion/models/metric.py`는 MAE와 Inception Score를 제공한다. |

## 독립 평가와 논문 수치의 관계

Results의 Morphology analysis는 CD를 예측·정답 점군의 양방향 평균 거리, HD를 최대 거리로 설명하고 결과를 mm로 보고한다. Methods의 부트스트랩 설명은 표본 집계에 관한 것이다. 메시에서 점군을 얻는 법과 방향별 가중치는 명시되지 않았다. [독립 평가기](../../eval_independent/README.md)는 동일 좌표계의 고유 정점 간 유클리드 최근접 거리를 사용한다. 분할 밀도와 정점 위치에 따라 같은 표면에서도 값이 달라지므로 Table 1과의 직접 비교에는 원 평가의 점군 구성 확인이 필요하다.
