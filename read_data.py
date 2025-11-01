import torch
import pickle
import numpy as np
from sklearn.model_selection import train_test_split

def unpickle_data(path):
    with open(path, 'rb') as f:
        dict = pickle.load(f, encoding='bytes')
    return dict


def read_data(path):

    train_data = []
    train_labels = []

    for i in range(1, 6):
        batch = unpickle_data(path + 'data_batch_' + str(i))
        train_data.append(batch[b'data'])
        train_labels.append(batch[b'labels'])

    train_data = np.concatenate(train_data)
    train_labels = np.concatenate(train_labels)

    # Test batch
    test_batch = unpickle_data(path + 'test_batch')
    test_data = test_batch[b'data']
    test_labels = test_batch[b'labels']

    test_data.size

    train_data = train_data.numpy() if isinstance(train_data, torch.Tensor) else train_data
    test_data = test_data.numpy() if isinstance(test_data, torch.Tensor) else test_data

    # Normalizar
    train_data_np = train_data.astype('float32') / 255.0
    test_data_np = test_data.astype('float32') / 255.0

    #train_data_np = train_data_np.reshape(-1, 3, 32, 32)
    #test_data_np = test_data_np.reshape(-1, 3, 32, 32)

    return train_data_np, train_labels, test_data_np, test_labels

def split_data(train_data, train_labels, percentage = 0.2):
    # Division
    train_data_final, val_data, train_labels_final, val_labels = train_test_split(
        train_data, 
        train_labels, 
        test_size=percentage,  # 10% for validation
        random_state=42,
        stratify=train_labels # keep proportion
    )

    print(f"Train set: {train_data_final.shape[0]} samples")
    print(f"Validation set: {val_data.shape[0]} samples")

    return train_data_final, val_data, train_labels_final, val_labels



