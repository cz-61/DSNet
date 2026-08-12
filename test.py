import os
#from multiprocessing import Pool

import time
import argparse
import torch
import torch.utils.tensorboard
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from datasets import *
from utils.misc import *
from utils.transforms import *
from models.denoiseCD import DenoiseNetCD
from models.utils import chamfer_distance_unit_sphere
from evaluate import Evaluator

def input_iter(input_dir):
    for fn in sorted(os.listdir(input_dir)):
        if fn[-3:] != 'xyz':
            continue
        pcl_noisy = torch.FloatTensor(np.loadtxt(os.path.join(input_dir, fn)))
        pcl_noisy, center, scale = NormalizeUnitSphere.normalize(pcl_noisy)
        yield {
            'pcl_noisy': pcl_noisy,
            'name': fn[:-4],
            'center': center,
            'scale': scale
        }

def main(noise):

    for resolution in args.resolutions:

        # Input/Output - 支持Kinect数据格式
        if args.dataset.startswith('Kinect'):
            # Kinect数据格式: Kinectv2_x_poisson_72
            if not noise:
                raise ValueError("Kinect数据集需要指定noise_lvl参数")
            input_dir = os.path.join(args.input_root, '%s_%s_%s_%s' % (args.dataset, 'x', 'poisson', noise))
        elif args.dataset.startswith('RueMadame'):
            # RueMadame数据格式: 直接使用数据集名称，不需要resolution和noise
            input_dir = os.path.join(args.input_root, args.dataset)
        else:
            # PUNet/PCNet数据集格式: dataset_resolution_poisson_noise
            if not resolution or not noise:
                raise ValueError("PUNet/PCNet数据集需要指定resolutions和noise_lvls参数，例如: --resolutions '50000_poisson' --noise_lvls '0.03'")
            input_dir = os.path.join(args.input_root, '%s_%s_%s' % (args.dataset, resolution, noise))

        save_title = '{dataset}_Ours{modeltag}_{tag}_{res}_{noise}'.format_map({
            'dataset': args.dataset,
            'modeltag': '' if args.niters == 1 else '%dx' % args.niters,
            'tag': args.tag,
            'res': resolution,
            'noise': noise
        })
        output_dir = os.path.join(args.output_root, save_title)

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)    # Output point clouds

        logger = get_logger('test_'+args.dataset+'_'+resolution+'_'+noise, output_dir)
        for k, v in vars(args).items():
            logger.info('[ARGS::%s] %s' % (k, repr(v)))

        # Model
        model = DenoiseNetCD.load_from_checkpoint(args.ckpt, args=args)
        model = model.to(args.device)

        # Denoise
        for data in input_iter(input_dir):
            logger.info(data['name'])
            pcl_noisy = data['pcl_noisy'].to(args.device)
            with torch.no_grad():
                model.eval()
                pcl_next = pcl_noisy
                for _ in range(args.niters):
                    if args.patch_stitching:
                        pcl_next = model.patch_based_denoise(pcl_noisy=pcl_next,
                                                            patch_size=args.patch_size,
                                                            seed_k=args.seed_k,
                                                            seed_k_alpha=args.seed_k_alpha,
                                                            )
                    elif not args.patch_stitching:
                        pcl_next = model.patch_based_denoise(pcl_noisy=pcl_next,
                                                            patch_size=args.patch_size,
                                                            seed_k=args.seed_k,
                                                            seed_k_alpha=args.seed_k_alpha,
                                                            )
                pcl_denoised = pcl_next.cpu()
                # Denormalize
                pcl_denoised = pcl_denoised * data['scale'] + data['center']

            save_path = os.path.join(output_dir, data['name'] + '.xyz')
            np.savetxt(save_path, pcl_denoised.numpy(), fmt='%.8f')

        if not args.skip_evaluation and not args.dataset.startswith('RueMadame'):
            # Evaluate
            evaluator = Evaluator(
                output_pcl_dir=output_dir,
                dataset_root=args.dataset_root,
                dataset='PUNet' if args.dataset.startswith('PUNet') else args.dataset,
                summary_dir=args.output_root,
                experiment_name=save_title,
                device=args.device,
                res_gts=resolution,
                logger=logger
            )
            evaluator.run()

if __name__ == '__main__':

    # Arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, required=True,
                        help='DSNet denoising checkpoint.')
    parser.add_argument('--router_ckpt', type=str, required=True,
                        help='Checkpoint of the pretrained noise discriminator.')
    parser.add_argument('--num_modules_to_use', type=int, default=None)
    parser.add_argument('--input_root', type=str, default='./data/examples')
    parser.add_argument('--output_root', type=str, default='./data/results')
    parser.add_argument('--dataset_root', type=str, default='./data')
    #parser.add_argument('--dataset', type=str, default='RueMadame')
    #parser.add_argument('--dataset', type=str, default='Kinect')
    parser.add_argument('--dataset', type=str, default='PUNet')
    parser.add_argument('--tag', type=str, default='')
    #Kinectv2数据集
    #parser.add_argument('--resolutions', type=str_list, default=['x_poisson']) # Set your test resolution
    #parser.add_argument('--noise_lvls', type=str_list, default=['50k']) # Set your test noise level
    # 其他数据集的参数示例：
    parser.add_argument('--resolutions', type=str_list, default=['50000_poisson']) # PCNet/PUNet
    parser.add_argument('--noise_lvls', type=str_list, default=['0.01']) # PCNet/PUNet
    # RueMadame 数据集参数（默认值，可通过命令行覆盖）
    #parser.add_argument('--resolutions', type=str_list, default=[''], help='Test resolutions, e.g., "50000_poisson" or "x_poisson" for Kinect')
    #parser.add_argument('--noise_lvls', type=str_list, default=[''], help='Test noise levels, e.g., "0.03" or "73" for Kinect')

    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--seed', type=int, default=2024)

    # Filtering parameters
    parser.add_argument('--patch_size', type=int, default=1000)
    parser.add_argument('--niters', type=int, default=1)
    parser.add_argument('--denoise_knn', type=int, default=None, help='kNN size to use during testing')

    # Patch stitching params
    parser.add_argument('--patch_stitching', action=argparse.BooleanOptionalAction,
                        default=True, help='Enable patch stitching.')
    parser.add_argument('--skip_evaluation', action='store_true',
                        help='Only write denoised point clouds; do not compute metrics.')
    parser.add_argument('--seed_k', type=int, default=6) # 6 for Kinect, 6 for small PCL, 6 for RueMadame PCL
    parser.add_argument('--seed_k_alpha', type=int, default=10) # 2 for Kinect, 10 for small PCL, 20 for RueMadame PCL
    args = parser.parse_args()
    seed_all(args.seed)
    # args.resolutions = ['']
    # args.noise_lvls = ['']
    # with Pool(len(args.noise_lvls)) as p:
    #     p.map(main, args.noise_lvls)
    for noise_lvl in args.noise_lvls:
        main(noise_lvl)
