from matplotlib.pyplot import cla
import numpy as np
import pandas as pd

import torch
from torch import optim
import torch.optim
import torch.nn as nn
from torch.optim import lr_scheduler
import torch.utils.data

import fontTools.ttLib
import PIL.ImageFont

import tqdm

import argparse
import json
import multiprocessing
import os
import sys

import sdmd.model
import sdmd.util

from typing import Any, Iterable, Sequence, Tuple


def train_one_epoch(encoder: nn.Module, classifier: nn.Module, criterion: nn.Module, optimizer: torch.optim.Optimizer, data_loader: torch.utils.data.DataLoader, device: torch.device, epoch: int, num_batches: int = None, freeze_encoder: bool = False) -> float:
    torch_dtype = torch.get_default_dtype()

    if freeze_encoder:
        encoder.eval()
    else:
        encoder.train()
    
    classifier.train()

    with tqdm.tqdm(desc=f'Epoch {epoch}') as pbar:
        if num_batches is not None:
            pbar.total = num_batches

        pbar.refresh()

        cum_loss = 0.0
        cum_weight = 0.0

        for batch_idx, (inputs, labels) in enumerate(data_loader):
            batch_size = inputs.shape[0]

            inputs = inputs.to(device, dtype=torch_dtype)
            labels = labels.to(device)

            if freeze_encoder:
                with torch.no_grad():
                    features = encoder(inputs)
            else:
                features = encoder(inputs)

            outputs = classifier(features)

            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                loss_scalar = loss.item()

            cum_loss += batch_size * loss_scalar
            cum_weight += batch_size

            mean_loss = cum_loss / cum_weight

            pbar.set_postfix(mean_loss=f'{mean_loss:.2e}', lr=optimizer.param_groups[0]['lr'])
            pbar.update()

    return mean_loss


def evaluate(encoder: nn.Module, classifier: nn.Module, criterion: nn.Module, data_loader: torch.utils.data.DataLoader, device: torch.device, num_batches: int = None) -> None:
    torch_dtype = torch.get_default_dtype()

    encoder.eval()
    classifier.eval()

    with tqdm.tqdm(desc=f'Evaluating') as pbar, torch.no_grad():
        if num_batches is not None:
            pbar.total = num_batches

        pbar.refresh()

        losses = []

        for batch_idx, (inputs, labels) in enumerate(data_loader):
            batch_size = inputs.shape[0]

            inputs = inputs.to(device, dtype=torch_dtype)
            labels = labels.to(device)

            features = encoder(inputs)

            outputs = classifier(features)

            losses.append(criterion(outputs, labels).cpu())

            pbar.update()

    losses = torch.cat(losses).numpy()

    mean_loss = np.mean(losses)
    loss_stdev = np.std(losses)

    print(f'Mean loss: \t{mean_loss:.2e}')
    print(f'Std dev: \t{loss_stdev:.2e}')
    print(f' 1%ile loss: \t{np.quantile(losses, 0.01):.2e}')
    print(f'10%ile loss: \t{np.quantile(losses, 0.1):.2e}')
    print(f'25%ile loss: \t{np.quantile(losses, 0.25):.2e}')
    print(f'50%ile loss: \t{np.median(losses):.2e}')
    print(f'75%ile loss: \t{np.quantile(losses, 0.75):.2e}')
    print(f'90%ile loss: \t{np.quantile(losses, 0.9):.2e}')
    print(f'99%ile loss: \t{np.quantile(losses, 0.99):.2e}')

    return


def load_data(dataset_config_path: str, size: int, generator: torch.Generator) -> Tuple[sdmd.model.SDMDDataset, Sequence[int], Sequence[int]]:
    dataset_config_basepath = os.path.dirname(dataset_config_path)

    with open(dataset_config_path, 'r') as fd:
        dataset_config = json.load(fd)
    
    data_csv_path = sdmd.util.abspath(dataset_config['data'], dataset_config_basepath)
    data_keys = tuple(dataset_config['data_keys'])

    data_df = pd.read_csv(data_csv_path, dtype={key: str for key in data_keys}, keep_default_na=False)

    characters_csv_path = sdmd.util.abspath(dataset_config['characters'], dataset_config_basepath)
    characters_df = pd.read_csv(characters_csv_path).set_index('codepoint', verify_integrity=True)

    fontset_config = load_fontset_config(sdmd.util.abspath(dataset_config['fontset'], dataset_config_basepath), size)

    cmaps = tuple(fontTools.ttLib.TTFont(font_spec['font']).getBestCmap() for font_spec in fontset_config)
    renderers = tuple(sdmd.model.TextRenderer(font_spec) for font_spec in fontset_config)

    df_list = []

    for font_idx, cmap in enumerate(cmaps):
        cmap_flg = data_df['codepoint'].isin(cmap.keys())

        aug_df = data_df[cmap_flg].copy()
        aug_df['font'] = font_idx

        df_list.append(aug_df)

    aug_df = pd.concat(df_list, ignore_index=True)
    aug_df.sort_values(['codepoint', 'font'], inplace=True)
    aug_df.reset_index(drop=True, inplace=True)

    train_flg = aug_df[['codepoint']].merge(characters_df[['train_flg']], how='left', left_on=['codepoint'], right_index=True)['train_flg'].fillna(False).values

    train_flg &= np.any((
        aug_df['codepoint'].between(0x4E00, 0x9FFF).values,   # CJK Unified Ideographs
        aug_df['codepoint'].between(0x3400, 0x4DBF).values,   # CJK Unified Ideographs A
    ), axis=0)

    dataset = sdmd.model.SDMDDataset(aug_df, data_keys, renderers)

    return dataset, np.nonzero(train_flg)[0], np.nonzero(~train_flg)[0]


def preload_glyphs(dataset: sdmd.model.SDMDDataset, indices: Iterable[int]) -> None:
    for k in tqdm.tqdm(indices, desc='Loading glyphs'):
        dataset[k]
    
    return


def load_fontset_config(fontset_config_path: str, base_size: int) -> Sequence[dict]:
    fontset_path = os.path.dirname(fontset_config_path)

    with open(fontset_config_path, 'r') as fd:
        fontset_config = json.load(fd)

    for font_spec in fontset_config:
        font_spec['font'] = sdmd.util.abspath(font_spec['font'], fontset_path)
        font_spec['size'] = round(font_spec['size'] * base_size)

    return tuple(fontset_config)


def main(args: Any) -> None:
    device = torch.device(args.device)

    size = args.size

    generator = torch.Generator().manual_seed(141421356)

    dataset, train_idxs, test_idxs = load_data(args.dataset, size, generator)

    if args.eval_recall:
        test_idxs = train_idxs

    if args.eval_fraction < 1:
        test_idxs = tuple(np.compress(np.diff(np.floor(np.arange(len(test_idxs)) * args.eval_fraction), prepend=0) == 1, test_idxs))

    num_workers = args.num_workers
    batch_size = args.batch_size

    train_dataset = sdmd.model.AugmentingDataset(torch.utils.data.Subset(dataset, train_idxs), size, random_translation_max=args.random_translation_max, do_memoize=True)
    test_dataset = sdmd.model.AugmentingDataset(torch.utils.data.Subset(dataset, test_idxs), size)

    train_sampler = torch.utils.data.RandomSampler(train_dataset, generator=generator)
    test_sampler = torch.utils.data.SequentialSampler(test_dataset)

    train_data_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, sampler=train_sampler, num_workers=num_workers, persistent_workers=(num_workers > 0), pin_memory=True)
    train_num_batches = int(np.ceil(len(train_dataset) / batch_size))

    test_data_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, sampler=test_sampler, num_workers=num_workers, persistent_workers=(num_workers > 0), pin_memory=True)
    test_num_batches = int(np.ceil(len(test_dataset) / batch_size))

    nums_classes = tuple(dataset.num_categories_dict.values())
    num_distinct = dataset.num_distinct
    size_hidden = min(4096, 4 << int(np.ceil(np.log2(num_distinct))))

    model_name = args.model

    if model_name == 'constant':
        model = sdmd.model.SDMDConstant(nums_classes)
    elif model_name == 'linear':
        model = sdmd.model.SDMDLinear(nums_classes, size * size)
    elif model_name == 'mlp':
        model = sdmd.model.SDMDMultilayerPerceptron(nums_classes, size_hidden, size * size)
    elif model_name == 'alexnet':
        encoder = sdmd.model.SDMDAlexNetEncoder()
        classifier = sdmd.model.SDMDAlexNetClassifier(nums_classes, size_hidden)
    elif model_name == 'vgg11bn':
        model = sdmd.model.SDMDVGG11BN(nums_classes, size_hidden)
    else:
        raise ValueError(f'unknown model: {model_name}')
    
    num_epochs = args.num_epochs
    start_epoch = 1

    criterion = sdmd.model.MultiNLLLoss()

    if args.eval_top1:
        eval_criterion = sdmd.model.MultiTop1Loss(reduction='none')
    else:
        eval_criterion = sdmd.model.MultiNLLLoss(reduction='none')

    encoder.to(device)
    classifier.to(device)

    optimizer = torch.optim.SGD(classifier.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)

    freeze_encoder = args.freeze_encoder

    if freeze_encoder:
        optimizer.add_param_group({'params': encoder.parameters(), 'lr': 0, 'momentum': 0, 'dampening': 0, 'weight_decay': 0, 'nesterov': False})
    else:
        optimizer.add_param_group({'params': encoder.parameters()})

    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=args.lr_decay_factor, patience=args.lr_patience, threshold=1e-4, threshold_mode='rel')

    num_checkpoints = args.num_checkpoints

    checkpoint_dir = os.path.abspath(args.checkpoint_dir)

    if not os.path.isdir(checkpoint_dir):
        os.makedirs(checkpoint_dir)

    checkpoint_device = torch.device('cpu')
    checkpoint_path = os.path.join(checkpoint_dir, 'classifier-checkpoint.pt')
    checkpoint = None

    resume_strict = not args.resume_nonstrict

    if args.no_resume:
        if args.resume_from is not None:
            raise ValueError('cannot specify both --no-resume and --resume-from')
    else:
        if args.resume_from is None:
            if os.path.isfile(checkpoint_path):
                checkpoint = torch.load(checkpoint_path, map_location=checkpoint_device)
        else:
            checkpoint = torch.load(args.resume_from, map_location=checkpoint_device)

    est_losses = []
    min_est_loss = np.inf
    must_rollback = False

    if checkpoint:
        encoder.load_state_dict(checkpoint['encoder'], strict=resume_strict)
        classifier.load_state_dict(checkpoint['classifier'], strict=resume_strict)

        if not args.resume_model_only:
            optimizer.load_state_dict(checkpoint['optimizer'])
            lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
            start_epoch = checkpoint['epoch'] + 1
            est_losses = list(checkpoint['est_losses'])
            min_est_loss = min(est_losses)

    if args.encoder_checkpoint:
        encoder_checkpoint = torch.load(args.encoder_checkpoint, map_location=checkpoint_device)

        encoder.load_state_dict(encoder_checkpoint['encoder'], strict=resume_strict)

    if args.eval_only:
        epochs = ()
    else:
        epochs = range(start_epoch, num_epochs + 1)

    if args.preload_glyphs and len(epochs) > 0:
        preload_glyphs(dataset, train_idxs)

    for epoch in epochs:
        est_loss = train_one_epoch(encoder, classifier, criterion, optimizer, train_data_loader, device, epoch, train_num_batches, freeze_encoder)

        if est_loss < min_est_loss:
            min_est_loss = est_loss
        elif not np.isfinite(est_loss):
            must_rollback = True
        elif len(est_losses) >= 20:
            est_loss_rank = sum(1 if est_loss > x else 0 for x in est_losses)

            if 4 * est_loss_rank >= len(est_losses):
                must_rollback = True
        
        if must_rollback:
            print('Emergency stop. Please reload from last checkpoint.', file=sys.stderr)
            return

        est_losses.append(est_loss)
        lr_scheduler.step(est_loss)

        checkpoint = {
            'encoder': encoder.state_dict(),
            'classifier': classifier.state_dict(),
            'optimizer': optimizer.state_dict(),
            'lr_scheduler': lr_scheduler.state_dict(),
            'epoch': epoch,
            'est_losses': est_losses,
        }

        new_checkpoint_name = f'classifier-checkpoint-{epoch % num_checkpoints}.pt'

        torch.save(checkpoint, os.path.join(checkpoint_dir, new_checkpoint_name))

        if os.path.exists(checkpoint_path):
            os.unlink(checkpoint_path)
        os.symlink(new_checkpoint_name, checkpoint_path)

    if args.preload_glyphs:
        preload_glyphs(dataset, test_idxs)

    evaluate(encoder, classifier, eval_criterion, test_data_loader, device, test_num_batches)

    return


def get_args_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Trains a model.')

    parser.add_argument('-i', '--dataset', default='data/mandarin-primary.json', type=str, help='path to dataset configuration')
    parser.add_argument('-m', '--model', default='alexnet', help='model to train')
    parser.add_argument('-d', '--device', default=('cuda' if torch.cuda.is_available() else 'cpu'), type=str, help='device to use')
    parser.add_argument('-j', '--num-workers', default=min(3, os.cpu_count() - 1), type=int, help='number of DataLoader workers')

    parser.add_argument('-s', '--size', default=384, type=int, help='canvas height/width (in pixels)')
    parser.add_argument('-z', '--random-translation-max', default=8, type=int, help='maximum horizontal/vertical displacement for random translation')
    parser.add_argument('--preload-glyphs', action='store_true', help='load all required glyphs in advance')

    parser.add_argument('-b', '--batch-size', default=32, type=int, help='batch size')
    parser.add_argument('-n', '--num-epochs', default=1000, type=int, help='total number of epochs to run')
    parser.add_argument('-l', '--lr', default=0.1, type=float, help='initial learning rate')
    parser.add_argument('-p', '--momentum', default=0.9, type=float, help='momentum factor for stochastic gradient descent')
    parser.add_argument('-w', '--weight-decay', default=1e-4, type=float, help='weight decay for stochastic gradient descent')
    parser.add_argument('--lr-decay-factor', default=0.1, type=float, help='factor by which to decrease learning rate')
    parser.add_argument('--lr-patience', default=8, type=float, help='number of epochs to wait for improvement')

    parser.add_argument('-o', '--checkpoint-dir', default='checkpoints', type=str, help='directory in which to write checkpoints')
    parser.add_argument('-k', '--num-checkpoints', default=10, type=int, help='number of checkpoints to keep')

    parser.add_argument('--no-resume', action='store_true', help='do not attempt to resume from last checkpoint')
    parser.add_argument('-r', '--resume-from', default=None, type=str, help='path to checkpoint to resume from')
    parser.add_argument('-R', '--resume-model-only', action='store_true', help='load only model parameters from checkpoint')
    parser.add_argument('--resume-nonstrict', action='store_true', help='ignore missing or unexpected parameters in checkpoint')

    parser.add_argument('-t', '--eval-only', action='store_true', help='only evaluate the model')
    parser.add_argument('--eval-recall', action='store_true', help='use the training set for evaluation (instead of the test set)')
    parser.add_argument('--eval-fraction', default=1.0, type=float, help='fraction of evaluation set to use')
    parser.add_argument('--eval-top1', action='store_true', help='evaluate using the top prediction of each axis')

    parser.add_argument('-e', '--encoder-checkpoint', default=None, type=str, help='path to checkpoint to initialize the encoder')
    parser.add_argument('--freeze-encoder', action='store_true', help='freeze the encoder')

    return parser


if __name__ == '__main__':
    args = get_args_parser().parse_args()
    main(args)