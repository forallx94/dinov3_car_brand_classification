import os
import shutil
import time
import argparse
import logging
import copy
from datetime import datetime, timezone, timedelta
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Dataset
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.cuda.amp as amp
from torchvision import ops

def setup_logger(output_dir, model_name, loss_type):
    """
    'Asia/Seoul' 시간대에 맞춰 루트 로거를 설정하고 로그 파일 이름을 동적으로 생성합니다.

    Args:
        output_dir (str): 로그 파일을 저장할 디렉토리.
        model_name (str): 로그 파일 이름에 사용될 모델 이름.
        loss_type (str): 로그 파일 이름에 사용될 손실 함수 이름.
    """
    KST = timezone(timedelta(hours=9))
    log_file = os.path.join(output_dir, f'training_log_{model_name}_{loss_type}_{datetime.now(KST).strftime("%Y%m%d-%H%M%S")}.log')

    # 루트 로거 설정
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    # 기존 핸들러 제거 (중복 방지)
    if logger.hasHandlers():
        logger.handlers.clear()

    # 포매터 생성 및 시간대 설정
    formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s')
    formatter.converter = lambda timestamp: datetime.fromtimestamp(timestamp, KST).timetuple()

    # 파일 핸들러
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # 스트림 핸들러
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    logging.info(f"Logger initialized. Log file: {log_file}")

class TruckDataset(Dataset):
    def __init__(self, csv_file, root_dir, split='train', task_type='brand', transform=None):
        self.root_dir = root_dir
        self.transform = transform
        
        # CSV 로드
        if not os.path.exists(csv_file):
            raise FileNotFoundError(f"CSV file not found: {csv_file}")
            
        df = pd.read_csv(csv_file)
        # split 컬럼 확인
        if 'split' not in df.columns:
            raise ValueError("CSV file must contain a 'split' column.")
            
        self.data = df[df['split'] == split].reset_index(drop=True)
        
        # 라벨 컬럼 선택
        self.label_col = 'brand_label' if task_type == 'brand' else 'detail_label'
        if self.label_col not in df.columns:
             raise ValueError(f"Label column '{self.label_col}' not found in CSV.")

        # 클래스 매핑 생성 (전체 데이터 기준)
        all_labels = sorted(df[self.label_col].dropna().unique())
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
            logging.error(f"Error loading {img_path}: {e}")
            # 이미지 로드 실패 시 검정색 이미지 대체 (에러 방지용)
            image = Image.new('RGB', (224, 224))

        if self.transform:
            image = self.transform(image)
            
        label_str = row[self.label_col]
        label = self.class_to_idx[label_str]
        
        return image, label

def get_model(model_name, num_classes, pretrained=True):
    """
    지정된 모델 이름에 따라 사전 학습된 모델과 관련 설정을 반환합니다.

    Args:
        model_name (str): 불러올 모델의 이름 (e.g., 'efficientnet_b0', 'mobilenet_v3_large').
        num_classes (int): 데이터셋의 클래스 수.
        pretrained (bool, optional): 사전 학습된 가중치를 사용할지 여부. Defaults to True.

    Raises:
        ValueError: 지원하지 않는 모델 이름이 입력된 경우 발생합니다.

    Returns:
        tuple: (model, weights, image_size) 튜플을 반환합니다.
            - model (torch.nn.Module): 불러온 모델 객체.
            - weights (torchvision.models.Weights): 모델의 사전 학습된 가중치 정보.
            - image_size (int): 모델에 입력으로 사용될 이미지의 크기.
    """
    model = None
    weights = None
    image_size = 224  # 기본 이미지 크기

    # EfficientNet 계열 모델 설정
    if model_name.startswith('efficientnet'):
        model_map = {
            'efficientnet_b0': (models.efficientnet_b0, models.EfficientNet_B0_Weights, 224),
            'efficientnet_b1': (models.efficientnet_b1, models.EfficientNet_B1_Weights, 240),
            'efficientnet_b2': (models.efficientnet_b2, models.EfficientNet_B2_Weights, 260),
            'efficientnet_b3': (models.efficientnet_b3, models.EfficientNet_B3_Weights, 300),
            'efficientnet_b4': (models.efficientnet_b4, models.EfficientNet_B4_Weights, 380),
            'efficientnet_b5': (models.efficientnet_b5, models.EfficientNet_B5_Weights, 456),
            'efficientnet_b6': (models.efficientnet_b6, models.EfficientNet_B6_Weights, 528),
            'efficientnet_b7': (models.efficientnet_b7, models.EfficientNet_B7_Weights, 600),
            'efficientnet_v2_s': (models.efficientnet_v2_s, models.EfficientNet_V2_S_Weights, 384),
            'efficientnet_v2_m': (models.efficientnet_v2_m, models.EfficientNet_V2_M_Weights, 480),
        }
        if model_name in model_map:
            model_func, weights_enum, size = model_map[model_name]
            weights = weights_enum.DEFAULT if pretrained else None
            model = model_func(weights=weights)
            image_size = size
        
        if model:
            num_ftrs = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(num_ftrs, num_classes)

    # MobileNet 계열 모델 설정
    elif model_name.startswith('mobilenet_v3'):
        if model_name == 'mobilenet_v3_large':
            weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            model = models.mobilenet_v3_large(weights=weights)
        elif model_name == 'mobilenet_v3_small':
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            model = models.mobilenet_v3_small(weights=weights)
        
        if model:
            num_ftrs = model.classifier[3].in_features
            model.classifier[3] = nn.Linear(num_ftrs, num_classes)
        image_size = 224

    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return model, weights, image_size

def train_one_epoch(model, criterion, optimizer, data_loader, device, scaler, loss_type):
    """
    모델을 한 에포크 동안 학습시킵니다.
    """
    model.train()
    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0

    for inputs, labels in data_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        # Automatic Mixed Precision (AMP) 컨텍스트
        with amp.autocast(enabled=torch.cuda.is_available()):
            outputs = model(inputs)
            loss = criterion(outputs, labels)

        # 역전파
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * inputs.size(0)
        
        _, preds = torch.max(outputs, 1)
        correct_predictions += torch.sum(preds == labels.data)
        total_predictions += labels.size(0)

    epoch_loss = running_loss / len(data_loader.dataset)
    epoch_acc = correct_predictions.double() / total_predictions if total_predictions > 0 else 0.0
    return epoch_loss, epoch_acc

def validate(model, criterion, data_loader, device, loss_type):
    """
    모델을 검증 데이터셋으로 평가합니다.
    """
    model.eval()
    running_loss = 0.0
    correct_predictions = 0
    total_predictions = 0
    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            with amp.autocast(enabled=torch.cuda.is_available()):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            correct_predictions += torch.sum(preds == labels.data)
            total_predictions += labels.size(0)
            
    epoch_loss = running_loss / len(data_loader.dataset)
    epoch_acc = correct_predictions.double() / total_predictions if total_predictions > 0 else 0.0
    return epoch_loss, epoch_acc

def main(args):
    """메인 학습 프로세스를 실행합니다."""
    # ====== 출력 디렉토리 생성 ======
    os.makedirs(args.output_dir, exist_ok=True)

    # ====== 로깅 설정 ======
    setup_logger(args.output_dir, args.model, args.loss)

    # ====== 기본 설정 ======
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.gpu_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_devices

    logging.info(f"Arguments: {args}")

    # ====== 데이터셋 & 클래스 정보 로드 (임시) ======
    # 모델 생성을 위해 클래스 수가 필요하므로 먼저 데이터셋을 가볍게 로드하거나 
    # TruckDataset 내부 로직을 사용하여 클래스 수만 파악
    
    logging.info(f"Preparing Datasets for Task: {args.task_type} from {args.csv_file}")
    
    # 모델 입력을 위한 임시 transform (get_model 후 업데이트 됨)
    temp_transform = transforms.ToTensor()
    
    try:
        # 클래스 수 확인을 위한 Train Dataset 생성
        full_train_dataset = TruckDataset(
            args.csv_file, args.data_root, split='train', 
            task_type=args.task_type, transform=temp_transform
        )
        classes = full_train_dataset.classes
        num_classes = len(classes)
    except Exception as e:
        logging.error(f"Failed to load dataset metadata: {e}")
        return

    logging.info(f"Found classes: {classes}")
    logging.info(f"Number of Classes: {num_classes}")

    # ====== 모델, 가중치, 이미지 크기 가져오기 ======
    model, weights, image_size = get_model(args.model, num_classes)
    
    logging.info(f"Using model: {args.model}")
    logging.info(f"Using loss: {args.loss}")
    logging.info(f"Input image size: {image_size}")

    # ====== 데이터 변환 (Augmentation) ======
    if weights:
        auto_transforms = weights.transforms()
    else: 
        auto_transforms = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.TrivialAugmentWide(),
        transforms.ToTensor(),
        transforms.Normalize(mean=auto_transforms.mean, std=auto_transforms.std),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.2), ratio=(0.3, 3.3), value='random'),
    ])
    val_transform = auto_transforms

    # ====== 데이터 로더 (재생성) ======
    train_dataset = TruckDataset(
        args.csv_file, args.data_root, split='train', 
        task_type=args.task_type, transform=train_transform
    )
    val_dataset = TruckDataset(
        args.csv_file, args.data_root, split='val', 
        task_type=args.task_type, transform=val_transform
    )

    logging.info(f"Class to index mapping: {train_dataset.class_to_idx}")
    logging.info(f"Train Size: {len(train_dataset)}, Val Size: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    # ====== 모델을 GPU로 이동 및 DataParallel 설정 ======
    model = model.to(device)
    if torch.cuda.device_count() > 1:
        logging.info(f"Using {torch.cuda.device_count()} GPUs!")
        model = nn.DataParallel(model)

    # ====== 손실 함수, 옵티마이저, 스케줄러 ======
    if args.loss == 'cross_entropy':
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    elif args.loss == 'focal_loss':
        # torchvision.ops.focal_loss는 multi-label classification을 위한 구현이므로,
        # multi-class classification에 맞게 수정하여 사용합니다.
        class FocalLoss(nn.Module):
            def __init__(self, alpha=0.25, gamma=2, reduction='mean'):
                super(FocalLoss, self).__init__()
                self.alpha = alpha
                self.gamma = gamma
                self.reduction = reduction

            def forward(self, inputs, targets):
                # multi-class focal loss 구현
                ce_loss = F.cross_entropy(inputs, targets, reduction='none')
                pt = torch.exp(-ce_loss)
                focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

                if self.reduction == 'mean':
                    return focal_loss.mean()
                elif self.reduction == 'sum':
                    return focal_loss.sum()
                return focal_loss
        criterion = FocalLoss()
    else:
        raise ValueError(f"Unsupported loss: {args.loss}")

    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    scaler = amp.GradScaler(enabled=torch.cuda.is_available())

    # ====== 메인 학습 루프 ======
    best_val_loss = float('inf')
    best_model_state = None
    best_epoch = 0
    early_stop_counter = 0
    start_time = time.time()

    logging.info("\nStarting training...")
    for epoch in range(args.num_epochs):
        train_loss, train_acc = train_one_epoch(model, criterion, optimizer, train_loader, device, scaler, args.loss)
        val_loss, val_acc = validate(model, criterion, val_loader, device, args.loss)
        
        # 학습률 스케줄러 업데이트
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)
        new_lr = optimizer.param_groups[0]['lr']
        if new_lr < old_lr:
            logging.info(f"Learning rate reduced from {old_lr:.6f} to {new_lr:.6f}")

        else:
            logging.info(f"Epoch {epoch+1}/{args.num_epochs} | "
                         f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
                         f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        # EarlyStopping 및 최적 모델 상태 저장
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_model_state = copy.deepcopy(model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict())
            early_stop_counter = 0
            logging.info(f"  -> Best model state updated at epoch {best_epoch} (validation loss improved).")
        else:
            early_stop_counter += 1
            logging.info(f"  -> EarlyStopping counter: {early_stop_counter}/{args.patience}")
            if early_stop_counter >= args.patience:
                logging.info("Early stopping triggered.")
                break

    end_time = time.time()
    
    # 학습 종료 후 최적 모델 저장
    best_model_path = None
    if best_model_state:
        best_model_path = os.path.join(args.output_dir, f'{args.model}_{args.loss}_epoch{best_epoch}.pth')
        torch.save(best_model_state, best_model_path)
        logging.info(f"\nTraining complete. Best model from epoch {best_epoch} saved to '{best_model_path}'")
    else:
        logging.info("\nTraining complete. No model was saved as validation loss did not improve.")

    logging.info(f"Total training time: {(end_time - start_time) / 60:.2f} minutes.")


if __name__ == '__main__':
    # 커맨드 라인 인자 파서 설정
    parser = argparse.ArgumentParser(description='Train a classifier model with various options.')
    
    parser.add_argument('--model', type=str, default='efficientnet_v2_s',
                        choices=['efficientnet_b0', 'efficientnet_b1', 'efficientnet_b2',
                                 'efficientnet_b3', 'efficientnet_b4', 'efficientnet_b5',
                                 'efficientnet_b6', 'efficientnet_b7', 'efficientnet_v2_s', 'efficientnet_v2_m',
                                 'mobilenet_v3_large', 'mobilenet_v3_small'],
                        help='Model architecture to train.')
    parser.add_argument('--loss', type=str, default='cross_entropy', 
                        choices=['cross_entropy', 'focal_loss'],
                        help='Loss function to use.')
    parser.add_argument('--batch_size', type=int, default=32, help='Input batch size for training.')
    parser.add_argument('--num_epochs', type=int, default=20, help='Number of epochs to train.')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='Learning rate for the optimizer.')
    parser.add_argument('--patience', type=int, default=3, help='Patience for early stopping.')
    
    # Dataset arguments changed to match train.py style
    parser.add_argument('--csv_file', type=str, default='data/dataset_split.csv', help='Path to the dataset split CSV.')
    parser.add_argument('--data_root', type=str, default='data/brand_2', help='Root directory of images.')
    parser.add_argument('--task_type', type=str, default='brand', choices=['brand', 'detail'], help='Task type: brand or detail classification.')
    
    parser.add_argument('--output_dir', type=str, default='output', help='Path to the output directory for logs and models.')
    # num_workers를 시스템의 CPU 코어 수로 자동 설정합니다.
    parser.add_argument('--num_workers', type=int, default=os.cpu_count() or 8, help='데이터 로딩에 사용할 워커 수. 기본적으로 CPU 코어 수를 사용하며, 감지 실패 시 8로 설정됩니다.')
    parser.add_argument('--gpu_devices', type=str, default='0', help='Comma-separated list of GPU device IDs to use.')

    args = parser.parse_args()
    main(args)