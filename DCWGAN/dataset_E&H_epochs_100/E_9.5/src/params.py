'''
params.py

Managers of all hyper-parameters

'''

import torch
import os
epochs = 100
batch_size = 20
soft_label = False
adv_weight = 0
d_thresh = 0.8
z_dim = 100
z_dis = "norm"
model_save_step = 1
# g_lr = 0.0001
# d_lr = 0.0001
# beta = (0.5, 0.99)
cube_len = 32
leak_value = 0.2
bias = False

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
data_dir = '../dataset/'
model_dir = 'aggregates/'  # change it to train on other data models
output_dir = '../outputs'
# images_dir = '../test_outputs'

os.remove("Label.txt")
f = open("Label.txt", 'a')
f.write('epochs ='+str(epochs))
f.write('\n')
f.write('batch_size ='+ str(batch_size))
f.write('\n')
f.write('soft_labels ='+ str(soft_label))
f.write('\n')
f.write('adv_weight ='+ str(adv_weight))
f.write('\n')
f.write('d_thresh =' + str(d_thresh))
f.write('\n')
f.write('z_dim =' + str(z_dim))
f.write('\n')
f.write('z_dis =' + str(z_dis))
f.write('\n')
f.write('model_images_save_step ='+ str(model_save_step))
f.write('\n')
f.write('data =' + str(model_dir))
f.write('\n')
f.write('device ='+ str(device))
f.write('\n')
# f.write('g_lr ='+ str(g_lr))
# f.write('\n')
# f.write('d_lr ='+ str(d_lr))
# f.write('\n')
f.write('cube_len ='+ str(cube_len))
f.write('\n')
f.write('leak_value =' + str(leak_value))
f.write('\n')
f.write('bias =' + str(bias))
f.write('\n')
f.close()

def print_params():
    l = 16
    print(l * '*' + 'hyper-parameters' + l * '*')

    print('epochs =', epochs)
    print('batch_size =', batch_size)
    print('soft_labels =', soft_label)
    print('adv_weight =', adv_weight)
    print('d_thresh =', d_thresh)
    print('z_dim =', z_dim)
    print('z_dis =', z_dis)
    print('model_images_save_step =', model_save_step)
    print('data =', model_dir)
    print('device =', device)
    # print('g_lr =', g_lr)
    # print('d_lr =', d_lr)
    print('cube_len =', cube_len)
    print('leak_value =', leak_value)
    print('bias =', bias)

    print(l * '*' + 'hyper-parameters' + l * '*')

