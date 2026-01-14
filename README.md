# Brand Classification Project with DINOv3

본 프로젝트는 **DINOv3 (Self-Supervised Learning)** 아키텍처를 기반으로 중장비 및 상용차의 브랜드(예: 현대, 볼보, 두산 등)를 식별하는 딥러닝 분류 모델 구축 프로젝트입니다. 원본 데이터의 구조화부터 전처리, 라벨링, 그리고 전이 학습(Transfer Learning)을 통한 모델 학습까지의 End-to-End 파이프라인을 포함하고 있습니다.

---

## Project Overview
대규모 데이터셋(LVD-1689M)으로 사전 학습된 **DINOv3** 모델을 활용하여 적은 양의 레이블 데이터로도 효과적인 특징 추출(Feature Extraction)이 가능한지 검증하고, 이를 실제 산업 현장의 브랜드 분류 문제에 적용합니다.
- **Task:** Multi-class Classification (Brand / Detail Model)
- **Methodology:** Linear Probing & Fine-tuning on DINOv3 Pre-trained Backbones
- **Baseline Comparison:** EfficientNet V2 (Supervised Learning)

---

## Directory Structure

```plaintext
📦brand_classification
 ┣ 📂data                  # Dataset Directory (Private/Restricted)
 ┃ ┣ 📂brand               # Raw Data Source
 ┃ ┣ 📂brand_2             # Structured Data (Hierarchical: Brand/Model)
 ┃ ┗ 📜dataset_split.csv   # Meta-data for Stratified Split
 ┣ 📂dinov3                # DINOv3 Submodule & Architectures
 ┣ 📂model                 # Model Checkpoints
 ┃ ┣ 📂pretrain            # Pre-trained DINOv3 Weights (.pth)
 ┃ ┗ 📂train               # Fine-tuned Model Weights
 ┣ 📜.gitignore
 ┣ 📜.gitmodules
 ┣ 📜label.ipynb           # Data Preprocessing & Interactive Labeling Tool
 ┣ 📜train.py              # Dino V3 Training Script (Transfer Learning)
 ┣ 📜efficientnet_train.py # Efficietnet Training Script (Supervised Learning)
 ┣ 📜LICENSE.md
 ┗ 📜README.md
```

---

## 🚀 Key Features

### 1. Advanced Data Pipeline (`label.ipynb`)
- **Interactive Labeling System:** 대화형 인터페이스를 통해 `data/brand`의 Raw 이미지를 확인하고 샘플링하여 `data/brand_2`로 효율적으로 분류합니다.
- **Auto-Structuring:** 비정형화된 파일명(예: `굴삭기_현대_01.jpg`)을 파싱하여 `{Brand}/{Model}`의 계층적 디렉토리 구조로 자동 정리합니다.
- **Stratified Split:** 클래스 불균형을 고려하여 Train(80%), Validation(10%), Test(10%) 비율로 계층적 분할을 수행하고 메타데이터(`dataset_split.csv`)를 생성합니다.

### 2. Robust Training Architecture (`train.py`)
- **DINOv3 Backbone Integration:** `ConvNeXt`, `ViT(Vision Transformer)` 등 다양한 아키텍처의 DINOv3 사전 학습 가중치를 로드하여 사용합니다.
- **Transfer Learning Strategy:**
  - **Linear Probing:** Backbone을 Freeze하고 Classifier Head만 학습하여 Feature Extraction 성능 검증.
  - **Fine-tuning:** 전체 레이어를 학습하여 도메인 특화 성능 극대화.
- **Flexible Task Switching:** 설정 변경만으로 브랜드 분류(`brand`)와 상세 차종 분류(`detail`) 간의 태스크 전환이 가능합니다.


### 3. Supervised Baseline Training (`efficientnet_train.py`)
- **EfficientNet V2 Architecture:** 학습 속도와 정확도의 균형이 뛰어난 EfficientNet V2(Small/Medium)를 사용하여 강력한 베이스라인을 구축합니다.
- **Robust Optimization:**
  - **Focal Loss:** 클래스 불균형 문제를 완화하기 위해 Cross Entropy 대신 Focal Loss를 적용할 수 있습니다.
  - **AMP (Automatic Mixed Precision):** 메모리 사용량을 줄이고 학습 속도를 가속화합니다.
  - **Scheduler:** `ReduceLROnPlateau`를 통해 Validation Loss 정체 시 학습률을 동적으로 조절합니다.


---

## 📊 Experiments & Analysis
본 프로젝트에서는 최적의 모델 선정을 위해 다양한 실험을 수행하였습니다. (Dataset: 26,886 Images)

| Model | Parameters | Pretraining | Epoch | Acc | Backbone Freeze |
|---|---|---| ---| ---| ---| 
| ConvNeXt Tiny | 29M | LVD-1689M | 10 | 79.36% | O | 
| ConvNeXt Tiny | 29M | LVD-1689M | 30 | 81.15% | O | 
| ConvNeXt Small | 50M | LVD-1689M | 50 | 81.78% | O | 
| ViT-S/16 distilled | 21M | LVD-1689M | 50 | 87.47% | O | 
| ViT-S+/16 distilled | 29M | LVD-1689M | 30 | 87.21% | O | 
| ViT-B/16 distilled | 86M | LVD-1689M | 30 | 90.70% | O | 
| **EfficientNet V2 Small** | **22M** | **IMAGENET1K_V1** | **14** | **97.06%** | **X** |
| ConvNeXt Tiny | 29M | LVD-1689M | 30 | 95.87% | X | 
| ViT-S/16 distilled | 21M | LVD-1689M | 30 | 92.90% | X | 


**Key Findings:**


### 📝 Key Findings & Discussion

#### 1. Performance Ceiling of Linear Probing (Freeze)
Backbone을 고정(Freeze)한 상태에서의 실험 결과, Epoch를 늘려도 성능 향상에 한계(Upper Bound)가 명확히 관찰되었습니다. 이는 1개의 Linear Layer만으로는 사전 학습된 범용 특징(General Features)을 중장비 브랜드 분류라는 특수한 도메인(Specific Domain)에 완벽히 매핑하기 어렵다는 점을 시사합니다. **즉, 도메인 갭을 줄이기 위해서는 Fine-tuning이 필수적입니다.**

#### 2. Architecture Comparison: ViT vs. CNN
동일한 Freeze 조건 하에서 **ViT-S (21M, 87.47%)**가 **ConvNeXt Tiny (29M, 81.15%)**보다 파라미터 수가 적음에도 불구하고 더 높은 성능을 보였습니다. 이는 DINOv3의 자가 지도 학습(SSL) 방식이 CNN 구조보다 Vision Transformer 구조에서 **더욱 강건하고 보편적인 특징(Universal Representations)**을 학습한다는 것을 입증합니다.

#### 3. Efficiency of Supervised Learning (EfficientNet V2)
ImageNet1K로 지도 학습된 **EfficientNet V2는 단 14 Epoch 만에 97.06%의 SOTA급 성능을 달성**했습니다.
- **해석:** 2.6만 장 규모의 데이터셋은 전이 학습(SSL)의 장점을 극대화하기엔 다소 많고, 바닥부터 특징을 학습(SL)하기엔 충분한 양입니다. EfficientNet은 분류 목적에 최적화된(Specialist) 구조이기에, 범용성(Generalist)을 지향하는 DINOv3보다 이 특정 태스크에서 수렴 속도와 최종 성능이 뛰어났습니다.

#### 4. The Trade-off: Generalist vs. Specialist
DINOv3 모델을 Unfreeze하여 학습해도 EfficientNet의 성능을 넘어서지 못한 점은 **"범용 모델(Generalist)의 한계"**로 해석될 수 있습니다.
- DINOv3는 어떤 이미지든 해석할 수 있는 '기본기'가 탄탄하지만, 특정 브랜드의 미세한 차이를 구분하는 '특기'는 부족했습니다.
- 반면 EfficientNet은 초기부터 정답(Label)을 보며 학습했기에 해당 도메인에 빠르게 특화되었습니다.

#### 5. Strategic Implications
실험 결과를 종합할 때, DINOv3의 도입은 다음과 같은 상황에서 가장 유효할 것으로 판단됩니다.
- **Few-shot Learning:** 데이터가 극도로 적은(100~1,000장 내외) 환경.
- **Large Scale Models:** ViT-B(86M) 이상의 대규모 모델을 사용하여 미세한 특징까지 잡아내야 하는 경우.
- **일반적인 상황(2만 장 이상)에서는 EfficientNet V2와 같은 효율적인 지도 학습 모델이 배포 및 운영 관점에서 더 유리할 수 있습니다.**
