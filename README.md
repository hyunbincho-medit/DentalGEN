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






