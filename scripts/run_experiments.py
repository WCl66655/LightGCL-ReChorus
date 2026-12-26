"""Run actual ReChorus Reader / Dataset / BaseRunner, with structured provenance."""
import argparse
import importlib
import json
import logging
import os
import platform
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ReChorus/src'))
from helpers.BaseReader import BaseReader
from helpers.BaseRunner import BaseRunner
from utils import utils


class RecordedRunner(BaseRunner):
    def __init__(self, args):
        super().__init__(args)
        self.history = []

    def fit(self, dataset, epoch=-1):
        start = time.perf_counter()
        value = super().fit(dataset, epoch)
        if not np.isfinite(value):
            raise RuntimeError('Non-finite training loss')
        self.history.append({'epoch': epoch, 'loss': value, 'seconds': time.perf_counter() - start})
        return value

    def evaluate(self, dataset, topks, metrics):
        with torch.no_grad():
            result = super().evaluate(dataset, topks, metrics)
        if dataset.phase == 'dev' and self.history and 'dev' not in self.history[-1]:
            self.history[-1]['dev'] = result
        return result


def _run(config):
    cls = getattr(importlib.import_module('models.general.' + config.model), config.model)
    parser = argparse.ArgumentParser()
    parser = cls.parse_model_args(BaseRunner.parse_runner_args(BaseReader.parse_data_args(parser)))
    args = parser.parse_args([])
    args.path = str(ROOT / 'ReChorus/data')
    args.dataset = config.dataset
    args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    args.train = 1
    args.random_seed = config.seed
    args.epoch, args.early_stop = config.epochs, 8
    args.batch_size, args.eval_batch_size = config.batch_size, 512
    args.emb_size, args.num_workers, args.buffer = 64, 0, 1
    args.topk, args.metric, args.main_metric = '5,10,20', 'HR,NDCG', 'NDCG@20'
    args.check_epoch, args.test_epoch = 0, -1
    args.lr, args.l2 = config.lr, (0 if config.model == 'LightGCL' else 1e-6)
    args.n_layers, args.svd_rank, args.cl_weight = 2, config.rank, config.cl_weight
    args.temperature, args.reg_weight, args.cl_chunk = 0.2, 1e-7, 256
    args.dropout = 0
    tag = f'{config.dataset}__{config.model}__s{config.seed}__{config.tag}'
    folder = ROOT / 'results' / tag
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'metrics.json').exists() and (folder / 'best.pt').exists() and not config.overwrite:
        print('Completed, skipping:', tag)
        return
    args.log_file, args.model_path = str(folder / 'train.log'), str(folder / 'best.pt')
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(args.log_file, encoding='utf-8'), logging.StreamHandler()], force=True)
    torch.set_num_threads(config.threads)
    utils.init_seed(config.seed)
    (folder / 'config.json').write_text(json.dumps(vars(args), default=str, indent=2), encoding='utf-8')
    start = time.perf_counter()
    corpus = BaseReader(args)
    model = cls(args, corpus).to(args.device)
    data = {p: cls.Dataset(model, corpus, p) for p in ['train', 'dev', 'test']}
    for ds in data.values():
        ds.prepare()
    runner = RecordedRunner(args)
    runner.train(data)
    dev = runner.evaluate(data['dev'], runner.topk, runner.metrics)
    with torch.no_grad():
        predictions = runner.predict(data['test'])
    test = runner.evaluate_method(predictions, runner.topk, runner.metrics)
    ranks = (predictions >= predictions[:, :1]).sum(axis=1)
    np.savez_compressed(folder / 'test_ranks.npz', users=np.array(data['test'].data['user_id']), ranks=ranks)
    result = {'model': config.model, 'dataset': config.dataset, 'seed': config.seed, 'tag': config.tag,
              'dev': dev, 'test': test, 'epochs_run': len(runner.history),
              'best_epoch': int(np.argmax([x['dev']['NDCG@20'] for x in runner.history])) + 1,
              'seconds': time.perf_counter() - start, 'parameters': model.count_variables(),
              'environment': {'python': platform.python_version(), 'torch': torch.__version__, 'device': str(args.device)}}
    (folder / 'history.json').write_text(json.dumps(runner.history, indent=2), encoding='utf-8')
    (folder / 'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('RESULT', json.dumps(result), flush=True)


def run(config):
    folder = ROOT / 'results' / f'{config.dataset}__{config.model}__s{config.seed}__{config.tag}'
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / '.runlock'
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            break
        except FileExistsError:
            if (folder / 'metrics.json').exists() and (folder / 'best.pt').exists() and not config.overwrite:
                print('Completed by another worker:', folder.name, flush=True)
                return
            time.sleep(1)
    try:
        _run(config)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=['BPRMF', 'LightGCN', 'LightGCL'], default='LightGCL')
    p.add_argument('--dataset', default='Grocery_and_Gourmet_Food')
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch_size', type=int, default=4096)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--rank', type=int, default=5)
    p.add_argument('--cl_weight', type=float, default=0.2)
    p.add_argument('--tag', default='main')
    p.add_argument('--overwrite', action='store_true')
    run(p.parse_args())
