import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import torchvision.transforms as transforms

# ===== TU CÓDIGO DE CARGA DE DATOS (sin cambios) =====

def reading_data(path):
    with open(path, 'rb') as f:
        dict = pickle.load(f, encoding='bytes')
    return dict

path = '../cifar-10-batches-py/'

train_data = []
train_labels = []

for i in range(1, 6):
    batch = reading_data(path + 'data_batch_' + str(i))
    train_data.append(batch[b'data'])
    train_labels.append(batch[b'labels'])

train_data = np.concatenate(train_data)
train_labels = np.concatenate(train_labels)

# Test batch
test_batch = reading_data(path + 'test_batch')
test_data = test_batch[b'data']
test_labels = test_batch[b'labels']

train_data = train_data.numpy() if isinstance(train_data, torch.Tensor) else train_data
test_data = test_data.numpy() if isinstance(test_data, torch.Tensor) else test_data

# Normalizar
train_data_np = train_data.astype('float32') / 255.0
test_data_np = test_data.astype('float32') / 255.0

train_data_cnn = train_data_np.reshape(-1, 3, 32, 32) 
test_data_cnn = test_data_np.reshape(-1, 3, 32, 32)

# Split train/validation
train_data_final, val_data, train_labels_final, val_labels = train_test_split(
    train_data_cnn, 
    train_labels, 
    test_size=0.2,
    random_state=42,
    stratify=train_labels
)

print(f"Train set: {train_data_final.shape[0]} samples")
print(f"Validation set: {val_data.shape[0]} samples")
print(f"Test set: {test_data_cnn.shape[0]} samples")
print(f"Total: {train_data_final.shape[0] + val_data.shape[0] + test_data_cnn.shape[0]}")


# ===== NUEVO: CUSTOM DATASET CON DATA AUGMENTATION =====

class CIFAR10AugmentedDataset(Dataset):
    def __init__(self, data, labels, augment=True):
        """
        data: numpy array shape (N, 3, 32, 32) - channels-first, normalized [0,1]
        labels: numpy array shape (N,)
        augment: si aplicar data augmentation
        """
        self.data = data
        self.labels = labels
        self.augment = augment
        
        if augment:
            # Transformaciones CON augmentation (para training)
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomCrop(32, padding=4),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.ToTensor(),
            ])
        else:
            # Transformaciones SIN augmentation (para val/test)
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.ToTensor(),
            ])
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        # Obtener imagen: shape (3, 32, 32)
        image = self.data[idx]
        
        # Convertir de channels-first (3, 32, 32) a channels-last (32, 32, 3) para PIL
        image = np.transpose(image, (1, 2, 0))
        
        # Asegurarse de que esté en rango [0, 255] para PIL
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)
        
        # Aplicar transformaciones
        image = self.transform(image)
        
        label = self.labels[idx]
        
        return image, label


# ===== CREAR DATASETS CON AUGMENTATION =====

# Training dataset CON augmentation
train_dataset_cnn = CIFAR10AugmentedDataset(
    train_data_final, 
    train_labels_final, 
    augment=True  # ← Data augmentation ACTIVADO
)

# Validation dataset SIN augmentation
val_dataset_cnn = CIFAR10AugmentedDataset(
    val_data, 
    val_labels, 
    augment=False  # ← Sin augmentation
)

# Test dataset SIN augmentation
test_dataset_cnn = CIFAR10AugmentedDataset(
    test_data_cnn, 
    test_labels, 
    augment=False  # ← Sin augmentation
)


# ===== CREAR DATALOADERS =====

batch_size = 128

train_loader_cnn = DataLoader(
    train_dataset_cnn, 
    batch_size=batch_size, 
    shuffle=True
)

val_loader_cnn = DataLoader(
    val_dataset_cnn, 
    batch_size=batch_size, 
    shuffle=False
)

test_loader_cnn = DataLoader(
    test_dataset_cnn, 
    batch_size=batch_size, 
    shuffle=False
)