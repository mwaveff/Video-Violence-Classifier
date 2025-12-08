import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn import CrossEntropyLoss
from tqdm.notebook import tqdm
from safetensors.torch import save_file
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score

# ІМПОРТИ З ВАШИХ МОДУЛІВ
from src.dataset import ViolenceVideoDataset, custom_collate_fn, prepare_data
from src.model import CNN_LSTM

# -------------------------------------------------------------------
# 0. ПІДГОТОВКА ДАНИХ ТА DATASET
# -------------------------------------------------------------------

# 🛑 ВИПРАВЛЕНИЙ ШЛЯХ:
BASE_PATH = '/kaggle/input/real-life-violence-situations-dataset/Real Life Violence Dataset/'
train_df, test_df = prepare_data(BASE_PATH)

# Створення DATASETS та DATALOADERS
if train_df.empty or test_df.empty:
    print("❌ Неможливо продовжити навчання: Датафрейми порожні.")
    exit()

train_dataset = ViolenceVideoDataset(train_df, is_train=True)
test_dataset = ViolenceVideoDataset(test_df, is_train=False)

BATCH_SIZE = 16 

loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=custom_collate_fn, num_workers=4)
val_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, collate_fn=custom_collate_fn, num_workers=4)

print(f"✅ Дані успішно завантажено та розділено. Знайдено {len(train_df) + len(test_df)} відео.")
print(f"✅ DataLoaders оптимізовано: Batch Size={BATCH_SIZE}, Workers=4.")


# -------------------------------------------------------------------
# 1. ІНІЦІАЛІЗАЦІЯ МОДЕЛІ
# -------------------------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_cnn_lstm = CNN_LSTM(num_classes=2).to(device)

print("📌 Model CNN-LSTM załadowany i gotowy.")

# -------------------------------------------------------------------
# 2. ГІПЕРПАРАМЕТРИ ТА ОПТИМІЗАТОР
# -------------------------------------------------------------------

learning_rate = 1e-4
num_epochs = 10 

criterion = CrossEntropyLoss()
optimizer = optim.Adam(model_cnn_lstm.parameters(), lr=learning_rate)

model_cnn_lstm.train()
print("\nПочаток Fine-Tuning CNN-LSTM...")

best_accuracy = 0.0

# -------------------------------------------------------------------
# 3. ЦИКЛ НАВЧАННЯ
# -------------------------------------------------------------------

for epoch in range(num_epochs):
    total_loss = 0
    total_batches = 0
    
    # A. Навчання (Train)
    model_cnn_lstm.train()
    
    for batch in tqdm(loader, desc=f"Epoch {epoch+1}/{num_epochs} (Train)"):
        if batch is None: continue 
            
        video = batch['video'].to(device)
        labels = batch['label'].to(device).long()
        
        optimizer.zero_grad()
        outputs = model_cnn_lstm(video)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        total_batches += 1
        
    avg_loss = total_loss / total_batches if total_batches > 0 else 0
    print(f"\n--- Epoch {epoch+1} ---")
    print(f"Avg Training Loss: {avg_loss:.4f}")

    # B. Валідація (Validation)
    model_cnn_lstm.eval()
    all_labels = []
    all_preds = []
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} (Validation)"):
            if batch is None: continue

            video = batch['video'].to(device)
            labels = batch['label'].to(device).long()
            
            outputs = model_cnn_lstm(video)
            _, predicted = torch.max(outputs.data, 1)
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

    # Розрахунок точності
    if len(all_labels) > 0:
        accuracy = accuracy_score(all_labels, all_preds) * 100
    else:
        accuracy = 0.0
        
    print(f"Validation Accuracy: {accuracy:.2f}%")
    
    # Зберігаємо найкращу модель
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        print("💡 Збережено найкращу модель (Best Accuracy: {:.2f}%)".format(best_accuracy))
        # Збереження state_dict
        model_cnn_lstm.cpu()
        save_file(model_cnn_lstm.state_dict(), "violence_classifier_cnn_lstm_best.safetensors")
        model_cnn_lstm.to(device)
        
    # Критерій зупинки
    if best_accuracy >= 85.0:
        print("\n✅ Цільової точності 85%+ досягнуто. Навчання завершено.")
        break

print("\n--- Процес навчання завершено ---")

# Фінальне збереження (якщо навчання не досягло 85% і не було зупинено)
if 'model_cnn_lstm' in locals():
    model_cnn_lstm.cpu()
    save_file(model_cnn_lstm.state_dict(), "violence_classifier_cnn_lstm_final.safetensors")
    print("\n✅ Фінальна версія моделі збережена.")