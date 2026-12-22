"""
ITC-OVAD training / evaluation entry.

Example (4 GPUs):
    torchrun --nproc_per_node=4 train.py \
        -c configs/itc-ovad/DOTAv1.5/itc_ovad_r50.yml \
        -t weights/rtdetr_r50vd_1x_objects365_from_paddle.pth -l

Adapted from RT-DETR (https://github.com/lyuwenyu/RT-DETR).
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse

import src.misc.dist as dist
from src.core import YAMLConfig
from src.solver import TASKS


def main(args, ) -> None:
    dist.init_distributed()
    if args.seed is not None:
        dist.set_seed(args.seed)

    assert not all([args.tuning, args.resume]), \
        'Only support from_scrach or resume or tuning at one time'

    update = {}
    if args.resume:
        update['resume'] = args.resume
    if args.tuning:
        update['tuning'] = args.tuning
    if args.amp:
        update['use_amp'] = True
    if args.load_openai_clip_weights:
        update['load_openai_clip_weights'] = True
    if args.output_dir:
        update['output_dir'] = args.output_dir

    cfg = YAMLConfig(args.config, **update)

    solver = TASKS[cfg.yaml_cfg['task']](cfg)

    if args.test_only:
        solver.val()
    else:
        solver.fit()

    if dist.is_dist_available_and_initialized():
        import torch.distributed as tdist
        tdist.barrier()
        tdist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='ITC-OVAD training')
    parser.add_argument('--config', '-c', type=str, required=True)
    parser.add_argument('--resume', '-r', type=str, help='resume training from a checkpoint')
    parser.add_argument('--tuning', '-t', type=str,
                        help='initialize from a checkpoint (e.g. RT-DETR R50vd Objects365), '
                             'skipping missing / mismatched keys')
    parser.add_argument('--load-openai-clip-weights', '-l', action='store_true', default=False,
                        help='with --tuning: replace the backbone with OpenAI CLIP-RN50 image/text weights')
    parser.add_argument('--output-dir', '-o', type=str, default=None, help='override output_dir in the config')
    parser.add_argument('--test-only', action='store_true', default=False)
    parser.add_argument('--amp', action='store_true', default=False)
    parser.add_argument('--seed', type=int, default=2024)
    args = parser.parse_args()

    main(args)
