'''
trainer.py

Train 3dgan models
'''

import torch
from torch import optim
from torch import nn
from utils import *
import os
from numpy import *
from model import net_G, net_D

# added
import datetime
import time
from tensorboardX import SummaryWriter
import matplotlib.pyplot as plt
import numpy as np
import params
from params import batch_size
from tqdm import tqdm
from torch import autograd


def save_train_log(writer, loss_D, loss_G, itr):
    scalar_info = {}
    for key, value in loss_G.items():
        scalar_info['train_loss_G/' + key] = value

    for key, value in loss_D.items():
        scalar_info['train_loss_D/' + key] = value

    for tag, value in scalar_info.items():
        writer.add_scalar(tag, value, itr)


def save_val_log(writer, loss_D, loss_G, itr):
    scalar_info = {}
    for key, value in loss_G.items():
        scalar_info['val_loss_G/' + key] = value

    for key, value in loss_D.items():
        scalar_info['val_loss_D/' + key] = value

    for tag, value in scalar_info.items():
        writer.add_scalar(tag, value, itr)


def trainer(args):
    # added for output dir
    save_file_path = params.output_dir + '/' + args.model_name
    print(save_file_path)  # ../outputs/dcgan
    if not os.path.exists(save_file_path):
        os.makedirs(save_file_path)

    # for using tensorboard
    if args.logs:
        model_uid = datetime.datetime.now().strftime("%d-%m-%Y-%H-%M-%S")
        # writer = SummaryWriter(params.output_dir+'/'+args.model_name+'/'+model_uid+'_'+args.logs+'/logs')
        writer = SummaryWriter(params.output_dir + '/' + args.model_name + '/' + args.logs + '/logs')

        image_saved_path = params.output_dir + '/' + args.model_name + '/' + args.logs + '/images'
        model_saved_path = params.output_dir + '/' + args.model_name + '/' + args.logs + '/models'

        if not os.path.exists(image_saved_path):
            os.makedirs(image_saved_path)
        if not os.path.exists(model_saved_path):
            os.makedirs(model_saved_path)

    # datset define
    # dsets_path = args.input_dir + args.data_dir + "train/"
    dsets_path = params.data_dir + params.model_dir + "all/"

    train_dsets = ShapeNetDataset(dsets_path, args, "train")
    # val_dsets = ShapeNetDataset(dsets_path, args, "val")

    train_dset_loaders = torch.utils.data.DataLoader(train_dsets, batch_size=params.batch_size, shuffle=True,
                                                     num_workers=1)
    # val_dset_loaders = torch.utils.data.DataLoader(val_dsets, batch_size=args.batch_size, shuffle=True, num_workers=1)

    dset_len = {"train": len(train_dsets)}
    dset_loaders = {"train": train_dset_loaders}
    # print (dset_len["train"])

    # model define
    D = net_D(args)
    G = net_G(args)

    # print total number of parameters in a model
    # x = sum(p.numel() for p in G.parameters() if p.requires_grad)
    # print (x)
    # x = sum(p.numel() for p in D.parameters() if p.requires_grad)
    # print (x)


    D.to(params.device)
    G.to(params.device)

    # criterion_D = nn.L1Loss()
    # criterion_D = nn.MSELoss()
    criterion_G = nn.L1Loss()
    # criterion_G = nn.L1Loss()

    itr_val = -1
    itr_train = -1
    a1 = array([])
    a2 = array([])
    a3 = array([])
    a4 = array([])
    a5 = array([])
    a6 = array([])
    a7 = array([])
    for epoch in range(params.epochs):

        start = time.time()

        for phase in ['train']:
            if phase == 'train':
                # if args.lrsh:
                #     D_scheduler.step()
                D.train()
                G.train()
            else:
                D.eval()
                G.eval()

            running_loss_G = 0.0
            running_loss_D = 0.0
            running_loss_D_r = 0.0
            running_loss_D_f = 0.0
            running_loss_adv_G = 0.0
            running_W_d = 0.0
            running_FID = 0.0
            for i, X in enumerate(tqdm(dset_loaders[phase])):

                # if phase == 'val':
                #     itr_val += 1

                if phase == 'train':
                    itr_train += 1

                X = X.to(params.device)
                # print (X)
                # print (X.size())

                batch = X.size()[0]
                # print (batch)

                Z = generateZ(args, batch)
                # print (Z.size())



                # ============= Train the discriminator =============#
                critic_iter = 5
                learning_rate1 = 0.001
                learning_rate2 = 0.001
                lambda_term = 5
                lambda_term2 = 5

                D_solver = optim.Adam(D.parameters(),lr=learning_rate1)
                G_solver = optim.Adam(G.parameters(),lr=learning_rate2)
                for d_iter in range(critic_iter):
                    D.zero_grad()
                    d_real = D(X)
                    d_real = d_real.mean(0).view(1)
                    #d_real.backward(torch.FloatTensor([-1]).to('cuda'))
                    #

                    Z = generateZ(args, batch)
                    fake = G(Z).detach()
                    d_fake = D(fake)
                    d_fake = d_fake.mean(0).view(1)
                    #d_fake.backward(torch.FloatTensor([1]).to('cuda'))


                    alpha = torch.rand((d_real.size(0), 1, 1, 1, 1)).to('cuda')
                    x_hat = alpha * X + (1 - alpha) * G(Z)
                    pred_hat = D(x_hat)
                    gradients = \
                        torch.autograd.grad(outputs=pred_hat, inputs=x_hat,
                                        grad_outputs=torch.ones(pred_hat.size()).to('cuda'),
                                        create_graph=True, retain_graph=True, only_inputs=True)[0]
                    gradient_penalty = lambda_term * ((gradients.view(gradients.size()[0], -1).norm(2, 1)-1) ** 2)
                    gradient_penalty = gradient_penalty.mean(0).view(1)
                    #gradient_penalty.backward(torch.FloatTensor([1]).to('cuda'))
                    # gradient_penalty.backward()
                    Mtag = 0

                    d1= D(X)
                    d1 =d1.view(gradients.size()[0], -1)
                    d_1= D(X)
                    d_1 =d_1.view(gradients.size()[0], -1)
                    d2 = D(X)
                    d2 = d2.view(gradients.size()[0], -1)
                    d_2= D(X)
                    d_2 = d_2.view(gradients.size()[0], -1)

                    ct = (d1 - d2).norm(2, dim=1) + 0.1 * (d_1 - d_2).norm(2, dim=1) - Mtag
                    ct_penalty = lambda_term2*ct
                    ct_penalty = ct_penalty.mean(0).view(1)

                    D_FID=D.get_l4
                    real_fid= D_FID(X)
                    real_fid_miu = real_fid.view(batch_size,2048)
                    real_fid_miu = real_fid_miu.mean(0).view(2048)

                    #real = real_fid.view(batch_size,2048) - real_fid_miu

                    fake_fid = D_FID(fake)
                    fake_fid_miu = fake_fid.view(batch_size,2048)
                    fake_fid_miu = fake_fid_miu.mean(0).view(2048)

                    #fake = fake_fid.view(batch_size,2048) - fake_fid_miu
                    #cov1 = torch.matmul(real.T, real) / (real.shape[0]-1)
                    #cov2 = torch.matmul(fake.T, fake) / (fake.shape[0] - 1)
                    cov1 = torch.cov(real_fid.view(batch_size,2048))
                    cov2 = torch.cov(fake_fid.view(batch_size,2048))
                    #print(cov1.shape)
                    sum1= (cov1+cov2-2*(cov1*cov2).sqrt())

                    FID=(((real_fid_miu-fake_fid_miu).norm())**2+torch.trace(sum1))*batch_size

                    d_loss = (-d_real+d_fake) + gradient_penalty+ct_penalty
                    d_loss.backward()

                    W_d= -(-d_real+d_fake)


                    # d_loss.backward()
                    D_solver.step()

                    real_labels = torch.ones_like(d_real).to(params.device)
                    fake_labels = torch.zeros_like(d_fake).to(params.device)
                    # print (d_fake.size(), fake_labels.size())

                    if params.soft_label:
                        real_labels = torch.Tensor(batch).uniform_(0.5, 1).to(params.device)
                        fake_labels = torch.Tensor(batch).uniform_(0, 0.5).to(params.device)

                # print (d_real.size(), real_labels.size())

                # d_real_loss = -torch.mean(d_real)

                # d_real_loss = -d_real
                # d_real_loss = d_real_loss.mean(0).view(1)

                # d_fake_loss = d_fake
                # d_fake_loss = d_fake_loss.mean(0).view(1)
                # d_fake_loss = torch.mean(d_fake)

                # =============== Train the generator ===============#
                G.zero_grad()
                Z = generateZ(args, batch)
                # print (X)
                fake = G(Z)
                g_fake = D(fake)
                g_fake = g_fake.mean(0).view(1)
                # g_fake.backward(torch.FloatTensor([-1]).to('cuda'))
                # adv_g_loss = -torch.mean(d_fake)
                # adv_g_loss = -d_fake
                # d_fake_loss = d_fake_loss.mean().mean(0).view(1)
                # print (fake.size(), X.size())

                recon_g_loss = torch.mean(fake)
                # recon_g_loss = criterion_G(fake, X)
                # g_loss = recon_g_loss + params.adv_weight * adv_g_loss
                g_loss = -g_fake
                g_loss.backward()

                # g_fake.backward()
                G_solver.step()

                if args.local_test:
                    # print('Iteration-{} , D(x) : {:.4} , G(x) : {:.4} , D(G(x)) : {:.4}'.format(itr_train, d_loss.item(), recon_g_loss.item(), adv_g_loss.item()))
                    print('Iteration-{} , D(x) : {:.4}, D(G(x)) : {:.4}'.format(itr_train, d_loss.item(),
                                                                                g_loss.item()))

                # =============== logging each 10 iterations ===============#

                running_loss_G += recon_g_loss.item() * X.size(0)
                running_loss_D += d_loss.item() * X.size(0)
                running_loss_D_r +=d_real.item() * X.size(0)
                running_loss_D_f += d_fake.item() * X.size(0)
                running_loss_adv_G += g_loss.item() * X.size(0)
                running_W_d += W_d.item() * X.size(0)
                running_FID += FID.item() * X.size(0)
                if args.logs:
                    loss_G = {
                        'adv_loss_G': g_loss,
                        'recon_loss_G': recon_g_loss,
                    }

                    loss_D = {
                        'adv_real_loss_D': d_real,
                        'adv_fake_loss_D': d_fake,
                    }

                    # if itr_val % 10 == 0 and phase == 'val':
                    #     save_val_log(writer, loss_D, loss_G, itr_val)

                    if itr_train % 10 == 0 and phase == 'train':
                        save_train_log(writer, loss_D, loss_G, itr_train)

            # =============== each epoch save model or save image ===============#
            epoch_loss_G = running_loss_G / dset_len[phase]
            epoch_loss_D = running_loss_D / dset_len[phase]
            epoch_loss_D_r = running_loss_D_r / dset_len[phase]
            epoch_loss_D_f = running_loss_D_f / dset_len[phase]
            epoch_loss_adv_G = running_loss_adv_G / dset_len[phase]
            epoch_W_d = running_W_d/ dset_len[phase]
            epoch_FID = running_FID / dset_len[phase]

            end = time.time()
            epoch_time = end - start

            print('Epochs-{} ({}) , Loss_D : {:.4}, Loss_G : {:.4},Loss_D_r : {:.4},Loss_D_f : {:.4}, W_d : {:.4}, FID : {:.4}'.format(epoch, phase, epoch_loss_D, epoch_loss_adv_G, epoch_loss_D_r, epoch_loss_D_f,epoch_W_d,epoch_FID))
            print('Elapsed Time: {:.4} min'.format(epoch_time / 60.0))
            a1 = r_[a1, epoch_loss_D]
            # a2 = r_[a2, epoch_loss_G]
            a3 = r_[a3, epoch_loss_adv_G]
            a4 = r_[a4, epoch_loss_D_r]
            a5 = r_[a5, epoch_loss_D_f]
            a6 = r_[a6, epoch_W_d]
            a7 = r_[a7, epoch_FID]


            if (epoch + 1) % params.model_save_step == 0:
                print('model_saved, images_saved...')
                torch.save(G.state_dict(), model_saved_path + '/G.pth')
                torch.save(D.state_dict(), model_saved_path + '/D.pth')

                samples = fake.cpu().data[:8].squeeze().numpy()
                # print (samples.shape)
                # image_saved_path = '../images'

                SavePloat_Voxels(samples, image_saved_path, epoch)

    import numpy
    numpy.savetxt(model_saved_path + "Loss_D.csv", a1, delimiter=',')
    numpy.savetxt(model_saved_path + "Loss_adv_G.csv", a3, delimiter=',')
    numpy.savetxt(model_saved_path + "Loss_adv_D_r.csv", a4, delimiter=',')
    numpy.savetxt(model_saved_path + "Loss_adv_D_f.csv", a5, delimiter=',')
    numpy.savetxt(model_saved_path + "Loss_adv_W_d.csv", a6, delimiter=',')
    numpy.savetxt(model_saved_path + "Loss_adv_FID.csv", a7, delimiter=',')


