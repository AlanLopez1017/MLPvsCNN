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
from data_to_loader import data_to_loader

def run(model_name):

    # Configuration
    batch_size = 128
    epochs = 50
    dropout_rate = 0.0
    augmentation = True

    train_loader, val_loader, test_loader, class_names = data_to_loader(batch_size, augmentation, model_name)

    # Model
    input_size = 3072 #3 * 32 * 32  # CIFAR-10 son 3x32x32
    hidden_sizes = [512, 256, 128]
    output_size = 10

    if model_name == 'MLP':
        device, model, criterion, optimizer = create_model(MLP, input_size, hidden_sizes, output_size, dropout_rate, model_name)
    elif model_name == 'CNN':
        device, model, criterion, optimizer = create_model(CNN, input_size, hidden_sizes, output_size, dropout_rate, model_name)

    save_name = f'./{model_name}/PRUEBASS_best_{model_name}_{batch_size}_{dropout_rate}_model_{augmentation}'
    history = train(model, device, optimizer, criterion, train_loader, val_loader, epochs, save_name + '.pth', early_stopping=True)
    
    model.load_state_dict(torch.load(save_name + '.pth'))
   
    cm = evaluate_model_and_metrics(model, test_loader, device, class_names, criterion)
    plot_cm(cm, class_names, save_name + '_cm.png')
    learning_curves(history, save_name + '_lc.png')
    inference_time(model, test_loader, device)

if __name__ == '__main__':
    model_name = 'MLP'  
    run(model_name)
