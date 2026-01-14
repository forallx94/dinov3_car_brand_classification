import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from sklearn.metrics import classification_report, accuracy_score
import numpy as np

# ==========================================
# 1. 설정 (Configuration)
# ==========================================
CSV_FILE = 'data/dataset_split.csv'
DATA_ROOT = 'data/brand_2'

# 학습 시 사용한 Pretrained Backbone 설정 (모델 초기화용)
LOCAL_WEIGHT_PATH = "./model/pretrain/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
MODEL_ARC = 'dinov3_vitb16'

# 학습 완료된 모델 가중치 경로
TASK_TYPE = 'brand'  # 'brand' 또는 'detail'
TRAINED_MODEL_PATH = f"./model/train/dinov3_vitb16_30epoch_best_model_brand.pth"

BATCH_SIZE = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==========================================
# 2. Dataset 정의 (train.py와 동일)
# ==========================================
class TruckDataset(Dataset):
    def __init__(self, csv_file, root_dir, split='train', task_type='brand', transform=None):
        self.root_dir = root_dir
        self.transform = transform
        
        # CSV 로드
        df = pd.read_csv(csv_file)
        
        # 해당 split 데이터만 필터링
        self.data = df[df['split'] == split].reset_index(drop=True)
        
        # 라벨 컬럼 선택
        self.label_col = 'brand_label' if task_type == 'brand' else 'detail_label'
            
        # 클래스 매핑 생성 (전체 데이터 기준 - 학습 시와 동일하게 맞춰야 함)
        # 주의: 학습 시와 동일한 순서의 클래스 매핑을 보장하기 위해 전체 데이터를 기준으로 다시 생성
        all_labels = sorted(df[self.label_col].unique())
        self.class_to_idx = {label: idx for idx, label in enumerate(all_labels)}
        self.idx_to_class = {idx: label for label, idx in self.class_to_idx.items()}
        self.classes = all_labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = os.path.join(self.root_dir, row['filepath'])
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            image = Image.new('RGB', (224, 224))

        if self.transform:
            image = self.transform(image)
            
        label_str = row[self.label_col]
        label = self.class_to_idx[label_str]
        
        return image, label

# ==========================================
# 3. 모델 정의 (train.py와 동일)
# ==========================================
class DINOv3Classifier(nn.Module):
    def __init__(self, num_classes, freeze_backbone=True):
        super().__init__()
        
        # 백본 로드
        self.backbone = torch.hub.load(
            './dinov3', 
            MODEL_ARC, 
            source='local', 
            weights=LOCAL_WEIGHT_PATH
        )
        
        # 임베딩 차원 확인 (더미 입력)
        with torch.no_grad():
            dummy = torch.randn(1, 3, 224, 224)
            out = self.backbone(dummy)
            embed_dim = out.shape[1]

        # 백본 Freeze
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # 분류기(Head)
        self.head = nn.Linear(embed_dim, num_classes)
        
    def forward(self, x):
        features = self.backbone(x)
        logits = self.head(features)
        return logits

# ==========================================
# 4. 평가 함수
# ==========================================
def evaluate():
    print(f"Start Evaluation for Task: {TASK_TYPE}")
    print(f"Loading weights from: {TRAINED_MODEL_PATH}")

    # Transform (Validation/Test용 - Augmentation 없음)
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 데이터셋 로드 (클래스 정보 획득용)
    # 학습 시 사용된 클래스 정보를 얻기 위해 train 데이터셋을 잠시 로드하거나 CSV 전체를 봄
    # 여기서는 TruckDataset 내부에서 전체 CSV를 보고 클래스를 정렬하므로, 
    # split='val'이나 'test'로 만들어도 클래스 매핑은 동일함 (dataset 정의 상)
    
    val_dataset = TruckDataset(CSV_FILE, DATA_ROOT, split='val', task_type=TASK_TYPE, transform=eval_transform)
    test_dataset = TruckDataset(CSV_FILE, DATA_ROOT, split='test', task_type=TASK_TYPE, transform=eval_transform)
    
    num_classes = len(val_dataset.classes)
    class_names = val_dataset.classes
    print(f"Classes ({num_classes}): {class_names}")

    # 모델 초기화
    model = DINOv3Classifier(num_classes=num_classes, freeze_backbone=True)
    
    # 학습된 가중치 로드
    if os.path.exists(TRAINED_MODEL_PATH):
        checkpoint = torch.load(TRAINED_MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(checkpoint)
        print("Model weights loaded successfully.")
    else:
        print(f"Error: Model file not found at {TRAINED_MODEL_PATH}")
        return

    model = model.to(DEVICE)
    model.eval()

    # 평가 실행 (Val & Test)
    for split_name, dataset in [('Validation', val_dataset), ('Test', test_dataset)]:
        if len(dataset) == 0:
            print(f"\n[{split_name}] Dataset is empty. Skipping.")
            continue

        dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
        
        print(f"\nEvaluating on {split_name} set ({len(dataset)} samples)...")
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in tqdm(dataloader):
                inputs = inputs.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        # 성능 지표 계산
        acc = accuracy_score(all_labels, all_preds)
        print(f"[{split_name}] Accuracy: {acc:.4f}")
        
        print(f"[{split_name}] Classification Report:")
        print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))

if __name__ == '__main__':
    evaluate()
