from read_data import read_data, split_data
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
    path = '../cifar-10-batches-py/'
    train_data, train_labels, test_data, test_labels = read_data(path)
    train_data, val_data, train_labels, val_labels = split_data(train_data, train_labels, 0.2) # 40,000 | 10,000 | 10,000

    batch_size = 128
    epochs = 50
    augmentation = False#True
    train_loader, val_loader, test_loader = to_loader(train_data, train_labels, val_data,
                                             val_labels, test_data, test_labels, batch_size, augmentation, model_name)
    
    # Architecture
    input_size = 3072
    hidden_sizes = [512, 256, 128] 
    output_size = 10
    dropout_rate = 0.0

    if model_name == 'MLP':
        device, model, criterion, optimizer = create_model(MLP, input_size, hidden_sizes, output_size, dropout_rate, model_name)
    elif model_name == 'CNN':
        device, model, criterion, optimizer = create_model(CNN_2, input_size, hidden_sizes, output_size, dropout_rate, model_name)

    save_name = f'./{model_name}/PRUEBAS_best_{model_name}_{batch_size}_{dropout_rate}_model_{augmentation}'
    history = train(model, device, optimizer, criterion, train_loader, val_loader, epochs, save_name + '.pth', early_stopping=True)
    

    model.load_state_dict(torch.load(save_name + '.pth'))
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                'dog', 'frog', 'horse', 'ship', 'truck']
    cm = evaluate_model_and_metrics(model, test_loader, device, class_names)
    plot_cm(cm, class_names, save_name + '_cm.png')
    learning_curves(history, save_name + '_lc.png')
    inference_time(model, test_loader, device)

if __name__ == '__main__':
    model_name = 'CNN'
    run(model_name)