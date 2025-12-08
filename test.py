import torch
import cv2
import numpy as np
import os
from safetensors.torch import load_file
from torchvision import transforms
import torch.nn as nn
from torchvision import models as torchvision_models

# ІМПОРТ КЛАСУ МОДЕЛІ
# class CNN_LSTM має бути визначений, тому імпортуємо його
try:
    from src.model import CNN_LSTM as ResNetLSTM 
except ImportError:
    # Запасний варіант, якщо model.py не вдалося імпортувати
    class ResNetLSTM(nn.Module):
        # Вставте клас CNN_LSTM сюди, якщо імпорт не працює
        pass

# --- КОНСТАНТИ ТА ТРАНСФОРМАЦІЇ ---
NUM_FRAMES = 10 # Використовуємо 10, як у вашому останньому тесті
TEST_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
])
FINAL_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.45, 0.45, 0.45], std=[0.225, 0.225, 0.225])
])

# -------------------------------------------------------------------
# 1. ФУНКЦІЯ ПІДГОТОВКИ ВІДЕО
# -------------------------------------------------------------------
def load_and_transform_single_video(path):
    cap = cv2.VideoCapture(path)
    frames = []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total <= NUM_FRAMES: total = 20
    
    step = max(total // NUM_FRAMES, 1)
    indices = list(range(0, total, step))[:NUM_FRAMES]

    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret or frame is None: continue 
        
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = TEST_TRANSFORM(frame)
        frame = FINAL_TRANSFORM(frame)
        frames.append(frame)
    
    cap.release()
    
    if len(frames) == 0:
        print(f"Помилка: Не вдалося завантажити жодного кадру з {os.path.basename(path)}.")
        return None
        
    while len(frames) < NUM_FRAMES:
        frames.append(frames[-1])
        
    video_tensor = torch.stack(frames) # (T, C, H, W)
    return video_tensor.permute(1, 0, 2, 3).unsqueeze(0)


# -------------------------------------------------------------------
# 2. ФУНКЦІЯ ПРОГНОЗУВАННЯ
# -------------------------------------------------------------------
def predict_violence(model, video_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    video_tensor = load_and_transform_single_video(video_path)
    
    if video_tensor is None:
        return "Не вдалося обробити відео."
        
    video_tensor = video_tensor.to(device)
    
    model.eval()
    with torch.no_grad():
        outputs = model(video_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        _, predicted_class = torch.max(outputs, 1)

    if predicted_class.item() == 1:
        result = "Насильство (Violence)"
    else:
        result = "Відсутність насильства (Non-Violence)"
        
    confidence = probabilities[0][predicted_class.item()].item() * 100

    return f"Прогноз: {result} з впевненістю {confidence:.2f}%"


# -------------------------------------------------------------------
# 3. ФУНКЦІЯ ЗАПУСКУ ТЕСТУВАННЯ
# -------------------------------------------------------------------
def run_single_test(video_path, model_weights_path="models/violence_classifier_cnn_lstm_best.safetensors"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Ініціалізація та завантаження моделі
    try:
        model = ResNetLSTM(num_classes=2)
    except NameError:
        print("🛑 Помилка: Клас ResNetLSTM не визначено або не імпортовано.")
        return
        
    state_dict = load_file(model_weights_path)
    model.load_state_dict(state_dict)
    model.to(device)
    print("✅ Модель успішно завантажено для тестування.")

    # 2. Прогноз
    result = predict_violence(model, video_path)
    print(f"\n--- Результат перевірки ---")
    print(f"Шлях до файлу: {video_path}")
    print(result)

# -------------------------------------------------------------------
# 4. ПРИКЛАД ВИКОНАННЯ (ДЛЯ ЛОКАЛЬНОГО ТЕСТУВАННЯ)
# -------------------------------------------------------------------
if __name__ == '__main__':
    # 🛑 ЦЕЙ БЛОК ПРАЦЮВАТИМЕ ЛИШЕ, ЯКЩО ВИ ВИЗНАЧИТЕ ПУТІ ДО ФАЙЛІВ
    # Використовуйте реальні шляхи, якщо ви тестуєте локально.
    
    # run_single_test("path/to/your/violence_video.mp4")
    # run_single_test("path/to/your/nonviolence_video.mp4")
    
    print("Будь ласка, запустіть цей файл, вказавши шлях до відео для тестування.")