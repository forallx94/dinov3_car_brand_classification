# Brand Classification Project

이 프로젝트는 DINOv3 아키텍처를 기반으로 중장비 및 상용차의 브랜드(예: 현대, 볼보, 두산 등)를 식별하는 딥러닝 분류 모델을 구축하기 위한 프로젝트입니다. 데이터셋의 전처리, 라벨링, 그리고 모델 학습을 위한 전체 파이프라인을 포함하고 있습니다.

## 📂 폴더 구조

```
📦brand_classification
 ┣ 📂data # 외부 공개 불가능 데이터 셋
 ┃ ┣ 📂brand # 원본 데이터
 ┃ ┣ 📂brand_2 # 구조화된 데이터 (브랜드/차종)
 ┃ ┗ 📜dataset_split.csv # 학습 데이터 메타정보
 ┣ 📂dinov3 # DINOv3 서브모듈
 ┣ 📂model
 ┃ ┣ 📂pretrain # Dino v3 사전학습 모델 (.pth)
 ┃ ┗ 📂train # 학습 완료된 모델 저장 경로
 ┣ 📜.gitignore
 ┣ 📜.gitmodules
 ┣ 📜label.ipynb # 데이터 전처리, 라벨링 및 CSV 생성 도구
 ┣ 📜LICENSE.md
 ┣ 📜README.md
 ┗ 📜train.py # 모델 학습 스크립트
```

## 🚀 주요 기능

1. **데이터 전처리 (`label.ipynb`)**
   - **인터랙티브 라벨링**: 원본 폴더(`data/brand`)의 이미지를 샘플링하여 확인하고, 대화형 인터페이스를 통해 `data/brand_2`로 분류 및 복사합니다.
   - **자동 구조화**: 폴더명(예: `굴삭기_현대`)이나 파일명 규칙을 파싱하여 `{브랜드}/{차종}` 계층 구조로 데이터를 자동 정리합니다.
   - **데이터셋 분할**: 정리된 데이터를 스캔하여 Train(80%), Validation(10%), Test(10%) 비율로 계층적 분할(Stratified Split)을 수행하고 `dataset_split.csv`를 생성합니다.

2. **모델 학습 (`train.py`)**
   - **DINOv3 백본 활용**: `dinov3_convnext_tiny` 사전 학습 모델을 사용하여 강력한 이미지 특징을 추출합니다.
   - **전이 학습 (Transfer Learning)**: 백본 네트워크를 고정(Freeze)하고 분류기(Head) 층만 학습시키는 Linear Probing 방식을 사용하여 효율적으로 학습합니다.
   - **유연한 태스크 설정**: 설정을 통해 브랜드 분류(`brand`) 또는 상세 차종 분류(`detail`)로 타겟을 변경할 수 있습니다.

## 🛠️ 시작하기

### 1. 환경 설정
필요한 Python 라이브러리를 설치합니다.
```bash
pip install torch torchvision pandas matplotlib pillow tqdm scikit-learn notebook
```

### 2. 사전 학습 모델 준비
DINOv3 사전 학습 가중치 파일이 필요합니다.
- 경로: `./model/pretrain/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth`

### 3. 데이터 준비
Jupyter Notebook을 실행하여 데이터를 처리합니다.
```bash
jupyter notebook label.ipynb
```
- 노트북 내의 셀을 순차적으로 실행하여 데이터를 정리하고 `dataset_split.csv`를 생성합니다.

### 4. 모델 학습
학습 스크립트를 실행합니다.
```bash
python train.py
```

`train.py` 내부의 주요 파라미터를 수정하여 학습 환경을 조정할 수 있습니다:
```python
BATCH_SIZE = 32
LEARNING_RATE = 0.001
NUM_EPOCHS = 30
TASK_TYPE = 'brand'  # 'brand' 또는 'detail'
```

학습 중 Validation 정확도(Acc)가 갱신될 때마다 최고 성능의 모델이 `./model/train/best_model_{TASK_TYPE}.pth`로 저장됩니다.

## 📝 라이선스
LICENSE.md 파일을 참조하세요.
