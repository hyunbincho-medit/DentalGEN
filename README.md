# 🦷 DentalGEN: A Foundation Generative AI Model for New Era of Automated Dental Restoration

<!-- > **DentalGEN: Full-stack Automated Dental Restoration via Multi-view Consistent Diffusion Model** > [Jiamin Wu](https://your-website.com), [Co-Author Name]...  
> *The University of Hong Kong (HKU)* -->

🚀 **News**: We are preparing the codebase for public release. And the tutorial is coming soon. Stay tuned!

<!-- ## 📝 Release Todo List

- [x] Release training code
- [x] Release inference code
- [ ] Release data preprocessing code (CBCT/IOS processing)
- [ ] Release training code -->

## 🛠️ Environment Setup

We have tested our code on NVIDIA A100 and RTX 3060 GPUs with **CUDA 11.8**. Follow the steps below to set up the environment.

### 1) Create Conda env and install PyTorch
We recommend using **Python 3.10+** and **PyTorch 2.0+**.

```bash
# 1. Create a virtual environment
conda create -n DentalGEN python=3.10 -y
conda activate DentalGEN

# 2. Install PyTorch (Adjust cuda version based on your driver)

# For CUDA 11.8
pip install torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu118](https://download.pytorch.org/whl/cu118)

# 3. Install diffusers ("0.22.0.dev0"). See official documents.
```

## 📦 데이터 보관 이력

47번 서버에서 `/data1`의 공간을 확보하려고 옮긴 자료를 기록한다. 원래 위치는 `/data1/hbcho/DentalGEN/` 아래다.

| 날짜 | 원래 위치 | 보관 위치 | 크기 (원본 → 압축) | 원본 |
|---|---|---|---:|---|
| 2026-12-30 | `data/crownfusion/scene` | `/data2/hbcho/DentalGEN_archive/crownfusion/scene.tar.zst` | 9.4GB → 2.9GB | 대조 후 삭제 |
| 2026-12-30 | `data/crownfusion/render` | `/data2/hbcho/DentalGEN_archive/crownfusion/render.tar.zst` | 10.9GB → 9.4GB | 대조 후 삭제 |

- **학습과 추론에는 필요 없다.** 학습 이미지(`data/crownfusion/train`)를 다시 만들 때만 복원한다.
- **`render.tar.zst`는 지우면 안 된다.** 11,256개 중 7,464개는 서버에 원본 메시가 없어 다시 렌더링할 수 없다.
- 체크섬과 자세한 설명은 보관 위치의 `README.md`에 있다.

복원 방법 (47번 서버, 약 20GB 필요):

```bash
cd /data2/hbcho/DentalGEN_archive/crownfusion
sha256sum -c SHA256SUMS
tar -I zstd -xf scene.tar.zst  -C /data1/hbcho/DentalGEN/data/crownfusion
tar -I zstd -xf render.tar.zst -C /data1/hbcho/DentalGEN/data/crownfusion
```
