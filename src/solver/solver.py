"""
Base solver: model / criterion / optimizer setup, checkpointing and weight loading.

Adapted from RT-DETR (https://github.com/lyuwenyu/RT-DETR).
"""
from datetime import datetime
from pathlib import Path
from typing import Dict

import torch

from src.misc import dist
from src.core import BaseConfig


class BaseSolver(object):
    def __init__(self, cfg: BaseConfig) -> None:
        self.cfg = cfg

    def setup(self, ):
        '''Avoid instantiating unnecessary classes
        '''
        cfg = self.cfg
        device = cfg.device
        self.device = device
        self.last_epoch = cfg.last_epoch

        self.model = dist.warp_model(cfg.model.to(device), cfg.find_unused_parameters, cfg.sync_bn)
        self.criterion = cfg.criterion.to(device)
        self.postprocessor = cfg.postprocessor

        # NOTE: load_tuning_state must run before the EMA instance is built
        if self.cfg.tuning:
            print(f'Tuning checkpoint from {self.cfg.tuning}')
            self.load_tuning_state(self.cfg.tuning, self.cfg.load_openai_clip_weights)

        self.scaler = cfg.scaler
        self.ema = cfg.ema.to(device) if cfg.ema is not None else None

        self.output_dir = Path(cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def train(self, ):
        self.setup()
        self.optimizer = self.cfg.optimizer
        self.lr_scheduler = self.cfg.lr_scheduler
        self.lr_warmup_scheduler = self.cfg.lr_warmup_scheduler

        # NOTE instantiating order
        if self.cfg.resume:
            print(f'Resume checkpoint from {self.cfg.resume}')
            self.resume(self.cfg.resume)

        self.train_dataloader = dist.warp_loader(self.cfg.train_dataloader,
                                                 shuffle=self.cfg.train_dataloader.shuffle)
        self.val_dataloader = dist.warp_loader(self.cfg.val_dataloader,
                                               shuffle=self.cfg.val_dataloader.shuffle)
        self.val_dataloader.novel_classNum_list = self.cfg.val_dataloader.novel_classNum_list

    def eval(self, ):
        self.setup()
        self.val_dataloader = dist.warp_loader(self.cfg.val_dataloader,
                                               shuffle=self.cfg.val_dataloader.shuffle)
        self.val_dataloader.novel_classNum_list = self.cfg.val_dataloader.novel_classNum_list

        if self.cfg.resume:
            print(f'resume from {self.cfg.resume}')
            self.resume(self.cfg.resume)

    def state_dict(self, last_epoch):
        state = {}
        state['model'] = dist.de_parallel(self.model).state_dict()
        state['date'] = datetime.now().isoformat()
        state['last_epoch'] = last_epoch

        if self.optimizer is not None:
            state['optimizer'] = self.optimizer.state_dict()
        if self.lr_scheduler is not None:
            state['lr_scheduler'] = self.lr_scheduler.state_dict()
        if self.lr_warmup_scheduler is not None:
            state['lr_warmup_scheduler'] = self.lr_warmup_scheduler.state_dict()
        if self.ema is not None:
            state['ema'] = self.ema.state_dict()
        if self.scaler is not None:
            state['scaler'] = self.scaler.state_dict()
        return state

    def load_state_dict(self, state):
        if getattr(self, 'last_epoch', None) and 'last_epoch' in state:
            self.last_epoch = state['last_epoch']
            print('Loading last_epoch')

        if getattr(self, 'model', None) and 'model' in state:
            if dist.is_parallel(self.model):
                self.model.module.load_state_dict(state['model'])
            else:
                self.model.load_state_dict(state['model'])
            print('Loading model.state_dict')

        if getattr(self, 'ema', None) and 'ema' in state:
            self.ema.load_state_dict(state['ema'])
            print('Loading ema.state_dict')

        if getattr(self, 'optimizer', None) and 'optimizer' in state:
            self.optimizer.load_state_dict(state['optimizer'])
            print('Loading optimizer.state_dict')

        if getattr(self, 'lr_scheduler', None) and 'lr_scheduler' in state:
            self.lr_scheduler.load_state_dict(state['lr_scheduler'])
            print('Loading lr_scheduler.state_dict')

        if getattr(self, 'lr_warmup_scheduler', None) and 'lr_warmup_scheduler' in state:
            self.lr_warmup_scheduler.load_state_dict(state['lr_warmup_scheduler'])
            print('Loading lr_warmup_scheduler.state_dict')

        if getattr(self, 'scaler', None) and 'scaler' in state:
            self.scaler.load_state_dict(state['scaler'])
            print('Loading scaler.state_dict')

    def resume(self, path):
        # load to cpu first to avoid cuda:0 memory spikes
        state = torch.load(path, map_location='cpu', weights_only=False)
        self.load_state_dict(state)

    def load_tuning_state(self, path, load_openai_clip_weights):
        """Load model weights for fine-tuning, skipping missing / shape-mismatched keys.

        Typical usage: RT-DETR (R50vd, Objects365) checkpoint for the hybrid encoder and
        decoder, plus (``load_openai_clip_weights=True``) OpenAI CLIP-RN50 weights for the
        image and text encoders (the RT-DETR backbone weights are discarded).
        """
        if 'http' in path:
            state = torch.hub.load_state_dict_from_url(path, map_location='cpu')
        else:
            state = torch.load(path, map_location='cpu', weights_only=False)

        if 'ema' in state:
            tuning_state_dict = state['ema']['module']
        elif 'model' in state:
            tuning_state_dict = state['model']
        else:
            tuning_state_dict = state

        module = dist.de_parallel(self.model)

        if load_openai_clip_weights:
            import open_clip

            # drop the RT-DETR (PResNet) backbone, use CLIP-RN50 image/text encoders instead
            for key in [k for k in tuning_state_dict.keys() if k.startswith('backbone.')]:
                del tuning_state_dict[key]

            clip_model, _, _ = open_clip.create_model_and_transforms('RN50', pretrained='openai')
            module_state = module.state_dict()
            missed_list = []
            for key, value in clip_model.state_dict().items():
                if key.startswith('visual.'):
                    new_key = 'backbone.image_model.' + key[len('visual.'):]
                else:
                    new_key = 'backbone.text_model.' + key
                if new_key in module_state:
                    tuning_state_dict[new_key] = value
                else:
                    missed_list.append(new_key)
            print(f'CLIP weights not used: {missed_list}')
            print('CLIP weights loaded!\n')

        stat, infos = self._matched_state(module.state_dict(), tuning_state_dict)
        module.load_state_dict(stat, strict=False)
        print(f'Load model.state_dict, {infos}')

    @staticmethod
    def _matched_state(state: Dict[str, torch.Tensor], params: Dict[str, torch.Tensor]):
        missed_list = []
        unmatched_list = []
        matched_state = {}
        for k, v in state.items():
            if k in params:
                if v.shape == params[k].shape:
                    matched_state[k] = params[k]
                else:
                    unmatched_list.append(k)
            else:
                missed_list.append(k)
        return matched_state, {'missed': missed_list, 'unmatched': unmatched_list}

    def fit(self, ):
        raise NotImplementedError('')

    def val(self, ):
        raise NotImplementedError('')
