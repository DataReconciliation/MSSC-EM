import os

os.environ['MKL_THREADING_LAYER'] = 'GNU'

import argparse
import json
import random

import numpy as np
import torch


parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=2021)
args = parser.parse_args()

seed = args.seed

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
os.environ['PYTHONHASHSEED'] = str(seed)

data_list = [
    'Structured/Amazon-Google',
    'Structured/BeerAdvo-RateBeer',
    'Structured/Fodors-Zagats',
    'Structured/DBLP-ACM',
    'Structured/iTunes-Amazon',
    'Dirty/DBLP-ACM',
    'Dirty/iTunes-Amazon',
    'Textual/Abt-Buy'
]

for data in data_list:
    configs = json.load(open('configs.json'))
    configs = {conf['name']: conf for conf in configs}
    config = configs[data]

    cmd = "python train.py --data_name '%s' --n_epoch %d --seed %d" % (
        data,
        config['epoch'],
        seed
    )

    if config['literal_channel']:
        cmd += ' --literal'

    if config['digital_channel']:
        cmd += ' --digital'

    if config['structure_channel']:
        cmd += ' --structure'

    if config['name_channel']:
        cmd += ' --name'

    # Add RAG-based information augmentation
    if config.get('use_rag', False):
        cmd += ' --use_rag'

        if config.get('knowledge_base_path'):
            cmd += " --knowledge_base_path '%s'" % config['knowledge_base_path']

        if config.get('rag_top_k'):
            cmd += ' --rag_top_k %d' % config['rag_top_k']

    print('Running command:')
    print(cmd)

    return_code = os.system(cmd)

    if return_code != 0:
        print('Experiment failed: {}'.format(data))
    else:
        print('Experiment completed: {}'.format(data))
