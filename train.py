import os
import argparse
from tqdm.auto import tqdm
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
import logging
from models.denoiseCD import DenoiseNetCD
from utils.misc import get_log_dir_name_tblogger, seed_all, str_list
import shutil
from pytorch_lightning.callbacks import LearningRateMonitor
from pytorch_lightning.strategies import DDPStrategy

def main(args):

    # Logging
    local_rank = int(os.environ.get('LOCAL_RANK', 0))

    if local_rank == 0:
        log_dir_name = get_log_dir_name_tblogger(name='D%s_' % (args.dataset))
        if args.resume_from_checkpoint is None:
            os.makedirs(os.path.join(args.log_root, log_dir_name))
        os.environ['LOG_DIR_NAME'] = log_dir_name
    else:
        log_dir_name = os.environ['LOG_DIR_NAME']

    log_dir = os.path.join(args.log_root, log_dir_name)
    if args.resume_from_checkpoint is not None:
        log_dir = os.path.dirname(args.resume_from_checkpoint)
        log_dir_name = os.path.basename(log_dir)
    os.makedirs(log_dir, exist_ok=True)

    # 复制脚本文件到日志目录
    if args.resume_from_checkpoint is None:
        files_to_save = ['./models/feature.py', './models/blocks.py','./models/utils.py', './models/denoiseCD.py']
        for file_ in files_to_save:
            shutil.copyfile(file_, os.path.join(log_dir, os.path.basename(file_)))

    # configure logging on module level, redirect to file
    logger = logging.getLogger('pytorch_lightning.core')
    logger.addHandler(logging.FileHandler(os.path.join(log_dir, 'run.log')))

    # Model
    logger.info('INFO: Building model...')
    model = DenoiseNetCD(args)

    for k, v in vars(args).items():
        logger.info('[ARGS::%s] %s' % (k, repr(v)))

    logger.info(repr(model))

    # Main loop
    try:
        logger.info('INFO: Start training...')
        # seed_everything(args.seed, workers=True)

        # 在创建Trainer实例时添加回调
        lr_monitor = LearningRateMonitor(logging_interval='step')

        # 根据GPU数量选择策略
        if isinstance(args.n_gpu, list) and len(args.n_gpu) > 1:
            # 多GPU使用DDP策略
            strategy = DDPStrategy(find_unused_parameters=True)
        else:
            # 单GPU不使用分布式策略
            strategy = "auto"

        # 创建一个RichProgressBar实例
        trainer = Trainer(
            accelerator='gpu',
            precision=32,#'16-mixed',
            devices=args.n_gpu,
            num_nodes=1,
            logger=TensorBoardLogger(args.log_root, name=log_dir_name),
            deterministic=False,
            max_epochs=800,
            check_val_every_n_epoch=args.save_interval,
            callbacks=[
                        ModelCheckpoint(
                             monitor='val_loss',
                             every_n_epochs=args.save_interval,
                             save_on_train_epoch_end=False,
                             save_top_k = -1,
                             dirpath=log_dir,
                             filename='denoisenet-epoch{epoch:02d}-val_loss{val_loss:.8f}',
                             auto_insert_metric_name=False
                        ),
                        lr_monitor,  # 添加这行
                    ],
            strategy=strategy
        )
        trainer.fit(model, ckpt_path=args.resume_from_checkpoint)
    except KeyboardInterrupt:
        logger.info('INFO: Terminating...')
        print('Terminating...')


if __name__ == '__main__':
    # Arguments
    parser = argparse.ArgumentParser()
    ## Dataset and loader
    parser.add_argument('--dataset_root', type=str, default='./data')
    parser.add_argument('--dataset', type=str, default='PUNet')
    parser.add_argument('--changelog', type=str, default='')
    parser.add_argument('--patches_per_shape_per_epoch', type=int, default=1000)
    parser.add_argument('--patch_ratio', type=float, default=1.2)
    parser.add_argument('--resolutions', type=str_list, default=['10000_poisson', '30000_poisson', '50000_poisson'], choices=[['x0000_poisson'], ['x0000_poisson', 'y0000_poisson'], ['x0000_poisson', 'y0000_poisson', 'z0000_poisson']])
    parser.add_argument('--noise_min', type=float, default=0.005)
    parser.add_argument('--noise_max', type=float, default=0.02)
    parser.add_argument('--train_batch_size', type=int, default=48)
    parser.add_argument('--val_batch_size', type=int, default=48)
    parser.add_argument('--noise_lvs', type=list, default=None)

    # parser.add_argument('--n_gpu', type=int, default=2)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--save_interval', type=int, default=1)
    parser.add_argument('--aug_rotate', type=eval, default=True, choices=[True, False])

    ## Optimizer and scheduler
    parser.add_argument('--sched_patience', default=2, type=int, help='Ierativative scheduler patience')
    parser.add_argument('--sched_factor', default=0.5, type=float)
    parser.add_argument('--min_lr', default=1e-9, type=float)
    parser.add_argument('--lr', type=float, default=1e-3)

    ## Training
    parser.add_argument('--seed', type=int, default=2024)
    parser.add_argument('--log_root', type=str, default='./logs/DSNet')
    parser.add_argument('--router_ckpt', type=str, required=True,
                        help='Checkpoint of the pretrained noise discriminator.')
    parser.add_argument('--val_noise', type=float, default=0.015)
    parser.add_argument('--resume_from_checkpoint', type=str, default=None)
    parser.add_argument('--num_modules', type=int, default=4, choices=[4],
                        help='Number of progressive DSNet stages (paper default: 4).')
    parser.add_argument('--noise_decay', type=int, default=4) # Noise decay is set to 16/T where T=num_modules or set to 1 for no decay
    # Ablation parameters
    parser.add_argument('--patch_size', type=int, default=1000)

    args = parser.parse_args()

    parser.add_argument('--devices', type=str, default='0',
                        help='Comma-separated GPU indices, for example 0,1,2,3.')
    args.n_gpu = [int(device) for device in args.devices.split(',')]
    main(args)
