import torch
import torchvision
import torchvision.transforms as transforms
from setup import *
from MLP import *
from MLP_2 import *
from CNN import *
from CNN_2 import *
from training import train
from evaluate_model_and_metrics import *
from plot_cm import plot_cm
from learning_curves import learning_curves
from inference_time import inference_time

def run(model_name):

    # Configuration
    batch_size = 128
    epochs = 50
    dropout_rate = 0.0
    augmentation = True

    # =====================
    # 2. Transformaciones
    # =====================
    if model_name == 'CNN':
        # CNN espera (C, H, W)
        transform_train = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465),
                                 (0.2023, 0.1994, 0.2010))
        ])
    else:
        # MLP trabaja con vectores aplanados → convertimos a tensor sin aumentar
        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465),
                                 (0.2023, 0.1994, 0.2010))
        ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010))
    ])

    # =====================
    # 3. Dataset y DataLoaders
    # =====================
    train_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform_train
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform_test
    )

    # Dividimos train en train/val
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(train_dataset, [train_size, val_size])
    val_dataset.dataset.transform = transform_test

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # =====================
    # 4. Modelo
    # =====================
    input_size = 3 * 32 * 32  # CIFAR-10 son 3x32x32
    hidden_sizes = [512, 256, 128]
    output_size = 10

    if model_name == 'MLP':
        device, model, criterion, optimizer = create_model(
            MLP, input_size, hidden_sizes, output_size, dropout_rate, model_name
        )
    elif model_name == 'CNN':
        device, model, criterion, optimizer = create_model(
            CNN_2, input_size, hidden_sizes, output_size, dropout_rate, model_name
        )

    # =====================
    # 5. Entrenamiento y evaluación
    # =====================
    save_name = f'./{model_name}/PRUEBAS_best_{model_name}_{batch_size}_{dropout_rate}_model_{augmentation}'
    history = train(
        model, device, optimizer, criterion,
        train_loader, val_loader, epochs,
        save_name + '.pth', early_stopping=True
    )

    model.load_state_dict(torch.load(save_name + '.pth'))

    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']

    cm = evaluate_model_and_metrics(model, test_loader, device, class_names)
    plot_cm(cm, class_names, save_name + '_cm.png')
    learning_curves(history, save_name + '_lc.png')
    inference_time(model, test_loader, device)


if __name__ == '__main__':
    model_name = 'MLP'  # o 'MLP'
    run(model_name)
