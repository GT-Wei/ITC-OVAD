"""
Detection solver: training loop (fit) and standalone evaluation (val).

Adapted from RT-DETR (https://github.com/lyuwenyu/RT-DETR).
"""
import time
import json
import datetime
import logging
import os

import torch
import torch.distributed as tdist
from torch.utils.data import Subset
from torch.utils.data.dataloader import DataLoader

from src.misc import dist
from src.data import get_coco_api_from_dataset
from src.data.ConcatDataset import ConcatDataset

from .solver import BaseSolver
from .det_engine import train_one_epoch, evaluate


class _MainProcessOnlyFilter(logging.Filter):
    def filter(self, record):
        if not tdist.is_available() or not tdist.is_initialized():
            return True
        return dist.get_rank() == 0


def setup_logger(logger_name="itc-ovad", log_file=None, log_level=logging.INFO):
    logger = logging.getLogger(logger_name)
    if len(logger.handlers):
        return logger

    logger.setLevel(log_level)
    logger.propagate = False

    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_handler.addFilter(_MainProcessOnlyFilter())
    console_handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.addHandler(console_handler)

    if log_file is not None and dist.is_main_process():
        file_handler = logging.FileHandler(log_file, mode="a")
        file_handler.setLevel(log_level)
        file_handler.addFilter(_MainProcessOnlyFilter())
        file_handler.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s:%(lineno)d: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"))
        logger.addHandler(file_handler)

    return logger


class DetSolver(BaseSolver):

    def _evaluate_all(self, module, logger):
        """Evaluate every sub-dataset of the validation ConcatDataset independently.

        Returns a flat dict {f'subdataset_{i}_{k}': v} and the list of coco evaluators.
        """
        val_loader = self.val_dataloader
        if not isinstance(val_loader.dataset, ConcatDataset):
            base_ds = get_coco_api_from_dataset(val_loader.dataset)
            test_stats, coco_evaluator = evaluate(
                module, self.criterion, self.postprocessor, val_loader,
                base_ds, self.device, self.output_dir, logger)
            return test_stats, [coco_evaluator]

        base_ds_list, base_ds_lens = get_coco_api_from_dataset(val_loader.dataset)
        combined, evaluators = {}, []
        start_idx = 0
        for i, (ds_coco, ds_len, novel_classNum) in enumerate(
                zip(base_ds_list, base_ds_lens, val_loader.novel_classNum_list)):
            end_idx = start_idx + ds_len
            sub_loader = DataLoader(
                Subset(val_loader.dataset, range(start_idx, end_idx)),
                batch_size=val_loader.batch_size,
                shuffle=False,
                num_workers=val_loader.num_workers,
                collate_fn=val_loader.collate_fn)

            logger.info(f'===== evaluating sub-dataset {i} ({ds_len} images) =====')
            sub_stats, sub_evaluator = evaluate(
                module, self.criterion, self.postprocessor, sub_loader,
                ds_coco, self.device, self.output_dir, logger, novel_classNum)

            for k, v in sub_stats.items():
                combined[f'subdataset_{i}_{k}'] = v
            evaluators.append(sub_evaluator)

            if self.output_dir and sub_evaluator is not None and "bbox" in sub_evaluator.coco_eval:
                dist.save_on_master(sub_evaluator.coco_eval["bbox"].eval,
                                    self.output_dir / f"eval_subdataset_{i}.pth")
            start_idx = end_idx
        return combined, evaluators

    def fit(self):
        self.train()
        args = self.cfg
        eval_interval = args.yaml_cfg.get('eval_epoch_interval', 5)

        logger = setup_logger(
            logger_name="itc-ovad",
            log_file=os.path.join(self.output_dir, "train_log.txt") if self.output_dir else None)

        logger.info("Start training")
        n_parameters = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f'Number of trainable params: {n_parameters}')

        best_stat = {'epoch': -1}
        start_time = time.time()
        for epoch in range(self.last_epoch + 1, args.epoches):

            if dist.is_dist_available_and_initialized():
                self.train_dataloader.sampler.set_epoch(epoch)

            train_stats = train_one_epoch(
                self.model, self.criterion, self.train_dataloader, self.optimizer, self.device, epoch,
                logger,
                args.clip_max_norm,
                print_freq=args.log_step, ema=self.ema, scaler=self.scaler,
                lr_warmup_scheduler=self.lr_warmup_scheduler,
            )

            if self.lr_warmup_scheduler is None or self.lr_warmup_scheduler.finished():
                self.lr_scheduler.step()

            if self.output_dir:
                checkpoint_paths = [self.output_dir / 'checkpoint.pth']
                if (epoch + 1) % args.checkpoint_step == 0:
                    checkpoint_paths.append(self.output_dir / f'checkpoint{epoch:04}.pth')
                for checkpoint_path in checkpoint_paths:
                    dist.save_on_master(self.state_dict(epoch), checkpoint_path)

            if eval_interval > 0 and (epoch % eval_interval == 0 or epoch == args.epoches - 1):
                module = self.ema.module if self.ema else self.model
                test_stats, _ = self._evaluate_all(module, logger)

                for k, v in test_stats.items():
                    if k not in best_stat or v[0] > best_stat[k]:
                        best_stat['epoch'] = epoch
                        best_stat[k] = v[0]
                logger.info(f'best_stat: {best_stat}')

                log_stats = {
                    **{f'train_{k}': v for k, v in train_stats.items()},
                    **{f'test_{k}': v for k, v in test_stats.items()},
                    'epoch': epoch,
                    'n_parameters': n_parameters,
                }
                if self.output_dir and dist.is_main_process():
                    with (self.output_dir / "log.txt").open("a") as f:
                        f.write(json.dumps(log_stats) + "\n")

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        logger.info('Training time {}'.format(total_time_str))

    def val(self, ):
        self.eval()
        module = self.ema.module if self.ema else self.model
        logger = setup_logger(
            logger_name="itc-ovad-eval",
            log_file=os.path.join(self.output_dir, "eval_log.txt") if self.output_dir else None)
        self._evaluate_all(module, logger)
