import torch
import cv2
import numpy as np
import pandas as pd
from glob import glob
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import os

# --- ВАЖЛИВА КОНСТАНТА ---
NUM_FRAMES = 20 # Залиште 20, якщо це те, що ви використовували у фінальному прогоні

# -------------------------------------------------------------------
# 1. КЛАС DATADET (ViolenceVideoDataset)
# -------------------------------------------------------------------

class ViolenceVideoDataset(Dataset):
    def __init__(self, df, frames=NUM_FRAMES, is_train=True):
        self.df = df.reset_index(drop=True)
        self.frames = frames
        
        # 1. Трансформації для PIL/NumPy (масштабування, обрізка, аугментація)
        if is_train:
            self.spatial_transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(),
            ])
        else:
            self.spatial_transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
            ])
        
        # 2. Фінальна нормалізація
        self.final_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.45, 0.45, 0.45], std=[0.225, 0.225, 0.225])
        ])

    def load_video(self, path):
        cap = cv2.VideoCapture(path)
        frames = []
        
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 1: total = 20 
        
        step = max(total // self.frames, 1)
        indices = list(range(0, total, step))[:self.frames]

        for i in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if not ret or frame is None: continue 
            
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) # BGR -> RGB
            frame = self.spatial_transform(frame)
            frame = self.final_transform(frame)
            frames.append(frame)
        
        cap.release()

        if len(frames) == 0:
            empty_frame = self.final_transform(torch.zeros((224, 224, 3), dtype=torch.uint8).numpy())
            frames = [empty_frame] * self.frames
        
        while len(frames) < self.frames:
            frames.append(frames[-1])
            
        return torch.stack(frames) # (T, C, H, W)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        try:
            video = self.load_video(row.file)
            # Вихідний формат: (C, T, H, W)
            return {
                "video": video.permute(1, 0, 2, 3), 
                "label": torch.tensor(row.label).long()
            }
        except Exception as e:
            # Якщо збій при декодуванні, повертаємо None
            print(f"Помилка обробки відео {row.file}: {e}")
            return None 

    def __len__(self):
        return len(self.df)

# -------------------------------------------------------------------
# 2. ФУНКЦІЯ COLLATER (custom_collate_fn)
# -------------------------------------------------------------------

def custom_collate_fn(batch):
    # Фільтрує недійсні (пошкоджені) зразки, які повертають None
    batch = [item for item in batch if item is not None]
    if not batch:
        return None 
    return torch.utils.data.dataloader.default_collate(batch)

# -------------------------------------------------------------------
# 3. ФУНКЦІЯ ПІДГОТОВКИ DF (Для train.py)
# -------------------------------------------------------------------

def prepare_data(base_path):
    try:
        non = glob(base_path + 'NonViolence/*.*')
        vio = glob(base_path + 'Violence/*.*')
        total_files = len(non) + len(vio)
        
        if total_files == 0:
            raise FileNotFoundError("Не знайдено відеофайлів.")
        
        label = [0] * len(non) + [1] * len(vio)
        df = pd.DataFrame(zip(non + vio, label), columns=['file', 'label'])
        
        train_df, test_df = train_test_split(df, test_size=0.2, shuffle=True, random_state=42)
        
        return train_df, test_df
        
    except Exception as e:
        print(f"Критична помилка при підготовці даних: {e}")
        return pd.DataFrame(columns=['file', 'label']), pd.DataFrame(columns=['file', 'label'])