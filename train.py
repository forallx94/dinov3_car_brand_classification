import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
import copy

# ==========================================
# 1. 설정 (Configuration)
# ==========================================
# CSV 파일과 데이터 루트 경로
CSV_FILE = 'data/dataset_split.csv'
DATA_ROOT = 'data/brand_2'

# 모델 가중치 경로
LOCAL_WEIGHT_PATH = "./model/pretrain/dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
MODEL_ARC = 'dinov3_vits16'

# 하이퍼파라미터
BATCH_SIZE = 32
LEARNING_RATE = 0.00001
NUM_EPOCHS = 30
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 실험 모드 ('brand': 브랜드 분류 / 'detail': 차종 분류)
TASK_TYPE = 'brand' 

# ==========================================
# 2. Dataset 정의
# ==========================================
class TruckDataset(Dataset):
    def __init__(self, csv_file, root_dir, split='train', task_type='brand', transform=None):
        self.root_dir = root_dir
        self.transform = transform
        
        # CSV 로드
        df = pd.read_csv(csv_file)
        self.data = df[df['split'] == split].reset_index(drop=True)
        
        # 라벨 컬럼 선택
        self.label_col = 'brand_label' if task_type == 'brand' else 'detail_label'
            
        # 클래스 매핑 생성 (전체 데이터 기준)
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
            # 이미지 로드 실패 시 검정색 이미지 대체 (에러 방지용)
            print(f"Error loading {img_path}: {e}")
            image = Image.new('RGB', (224, 224))

        if self.transform:
            image = self.transform(image)
            
        label_str = row[self.label_col]
        label = self.class_to_idx[label_str]
        
        return image, label

# ==========================================
# 3. 모델 정의 (DINOv3 + Classifier)
# ==========================================
class DINOv3Classifier(nn.Module):
    def __init__(self, num_classes, freeze_backbone=True):
        super().__init__()
        
        # 1. 백본 로드 (Local Source)
        self.backbone = torch.hub.load(
            './dinov3', 
            MODEL_ARC, 
            source='local', 
            weights=LOCAL_WEIGHT_PATH
        )
        
        # 2. 임베딩 차원 확인
        # 더미 입력으로 출력 크기 확인
        with torch.no_grad():
            dummy = torch.randn(1, 3, 224, 224)
            out = self.backbone(dummy)
            embed_dim = out.shape[1]
            print(f"Backbone Output Dimension: {embed_dim}")

        # 3. 백본 Freeze (학습 안 되게 고정)
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            print("Backbone is frozen.")

        # 4. 분류기(Head) 추가
        # 간단한 Linear Layer 하나만 추가 (Linear Probing)
        self.head = nn.Linear(embed_dim, num_classes)
        
    def forward(self, x):
        # 특징 추출
        features = self.backbone(x)
        # 분류
        logits = self.head(features)
        return logits

# ==========================================
# 4. 학습 함수
# ==========================================
def train_model():
    # 전처리
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.AutoAugment(policy=transforms.AutoAugmentPolicy.IMAGENET), # AutoAugment 적용
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 데이터셋 & 로더
    print(f"Preparing Datasets for Task: {TASK_TYPE}")
    train_dataset = TruckDataset(CSV_FILE, DATA_ROOT, split='train', task_type=TASK_TYPE, transform=train_transform)
    val_dataset = TruckDataset(CSV_FILE, DATA_ROOT, split='val', task_type=TASK_TYPE, transform=val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
    num_classes = len(train_dataset.classes)
    print(f"Number of Classes: {num_classes}")
    print(f"Classes: {train_dataset.classes}")

    # 모델 생성
    model = DINOv3Classifier(num_classes=num_classes, freeze_backbone=False)
    model = model.to(DEVICE)

    # 손실함수 & 최적화
    criterion = nn.CrossEntropyLoss()
    # 파라미터 중 requires_grad=True인 것만 학습 (즉, head만 학습)
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)

    # 학습 루프
    best_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())

    for epoch in range(NUM_EPOCHS):
        print(f'\nEpoch {epoch+1}/{NUM_EPOCHS}')
        print('-' * 10)

        # 각 에포크는 학습과 검증 단계를 가짐
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
                dataloader = train_loader
            else:
                model.eval()
                dataloader = val_loader

            running_loss = 0.0
            running_corrects = 0

            # tqdm으로 진행률 표시
            pbar = tqdm(dataloader, desc=f"{phase}")
            for inputs, labels in pbar:
                inputs = inputs.to(DEVICE)
                labels = labels.to(DEVICE)

                optimizer.zero_grad()

                # 순전파
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    # 역전파
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                # 통계
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                
                # tqdm 업데이트
                pbar.set_postfix({'loss': loss.item()})

            epoch_loss = running_loss / len(dataloader.dataset)
            epoch_acc = running_corrects.double() / len(dataloader.dataset)

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            # 모델 저장 (Validation 성능 기준)
            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
                torch.save(model.state_dict(), f"./model/train/{MODEL_ARC}_{NUM_EPOCHS}epoch_best_model_{TASK_TYPE}.pth")
                print("🌟 Best Model Saved!")

    print(f'\nTraining complete. Best Val Acc: {best_acc:.4f}')

if __name__ == '__main__':
    train_model()