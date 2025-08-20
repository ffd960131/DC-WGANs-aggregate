import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

import argparse
from trainer import trainer
import torch
from tester import tester
import params
import scipy

test_h = False
# False: train
# True: test

def str2bool(v):
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def main():
    # add arguments
    parser = argparse.ArgumentParser()

    # loggings parameters
    parser.add_argument('--logs', type=str, default='All', help='logs by tensorboardX')
    parser.add_argument('--local_test', type=str2bool, default=False, help='local test verbose')
    parser.add_argument('--model_name', type=str, default="wdcgan", help='model name for saving')
    parser.add_argument('--test', type=str2bool, default=False, help='call tester.py')
    parser.add_argument('--use_visdom', type=str2bool, default=False, help='visualization by visdom')
    args = parser.parse_args()

    # list params
    params.print_params()

    # run program
    if not test_h:
        trainer(args)
    else:
        tester(args)


if __name__ == '__main__':
    main()
