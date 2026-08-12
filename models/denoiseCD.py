import logging
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import pytorch3d.ops
from pytorch3d.ops import knn_points
import pytorch3d.loss.chamfer as cd_loss
import numpy as np
from .feature import FeatureExtraction
# from .feature import FeatureExtraction2
import pytorch_lightning as pl
from datasets.pcl import *
from datasets.patch import *
from utils.misc import *
from utils.transforms import *
from models.utils import chamfer_distance_unit_sphere
from models.utils import farthest_point_sampling
from torch.cuda.amp import autocast
from .InfoCD import *
# from models.utils import get_entropy_B
from .classify_nal import Classify_nal

def get_layer_depth(rho, L, N_min, gamma):
    """
    根据可恢复性因子 rho，计算U-Net的处理层数 lambda。

    Args:
        rho (float): 可恢复性因子，范围 (0, 1]。
        L (int): 最大深度。
        N_min (int):最小处理深度。
        gamma (float): 控制曲线形状的超参数，gamma > 0。

    Returns:
        int: 计算出的处理层数 lambda。
    """
    # 安全检查，防止 rho 为 0 或负数导致 log 计算错误
    if rho <= 0:
        return L

    # 1. 基础转换 f(rho)
    log_transform = np.log(gamma * rho + 1) / np.log(gamma + 1)

    # 2. 线性映射到 [N_min, L] 范围
    continuous_lambda = L - (L - N_min) * log_transform

    # 3. 四舍五入并裁剪到有效范围
    rounded_lambda = np.round(continuous_lambda)
    final_lambda = np.clip(rounded_lambda, N_min, L)

    return int(final_lambda)



class DenoiseNetCD(pl.LightningModule):

    def __init__(self, args):
        super().__init__()
        self.save_hyperparameters()
        self.args = args

        # Set number of modules first
        self.num_modules = getattr(args, 'num_modules', 4)

        # Set noise decay parameter
        self.noise_decay = getattr(args, 'noise_decay', 4)

    # 设置动态路由的超参数
        self.L = self.num_modules
        self.N_min = 1  # 最小处理深度
        self.gamma = 0.1  # 控制曲线形状的超参数


        # Create feature networks
        self.feature_nets = nn.ModuleList()
        for _ in range(self.num_modules):
            self.feature_nets.append(FeatureExtraction())

        # The noise discriminator controls dynamic routing and is released as a
        # separate checkpoint.
        router_ckpt = getattr(args, 'router_ckpt', None)
        if not router_ckpt:
            raise ValueError(
                'A noise-discriminator checkpoint is required. '
                'Pass it with --router_ckpt.'
            )
        self.scale_net = Classify_nal.load_from_checkpoint(
            router_ckpt, map_location='cpu'
        )
        # 冻结rho分类器的参数
        for param in self.scale_net.parameters():
            param.requires_grad = False
        self.scale_net.eval()



        self.console_logger = logging.getLogger('pytorch_lightning.core')

        self.val_out = []
        self.train_out = []

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.feature_nets.parameters(),
            lr=self.args.lr,
        )
        scheduler = {
            'scheduler': ReduceLROnPlateau(optimizer, patience=self.args.sched_patience, factor=self.args.sched_factor,
                                           min_lr=self.args.min_lr),
            'interval': 'epoch',
            'frequency': 5,
            'monitor': 'val_loss',
        }
        return [optimizer], [scheduler]
        # return {'optimizer': optimizer, 'lr_scheduler': {'scheduler': scheduler, 'monitor': 'val_loss'}}

    def train_dataloader(self):
        # Datasets and loaders
        train_dset = PairedPatchDataset(
            datasets=[
                PointCloudDataset(
                    root=self.args.dataset_root,
                    dataset=self.args.dataset,
                    split='train',
                    resolution=resl,
                    transform=standard_train_transforms(noise_std_max=self.args.noise_max,
                                                        noise_std_min=self.args.noise_min, rotate=self.args.aug_rotate)
                ) for resl in self.args.resolutions
            ],
            split='train',
            patch_size=self.args.patch_size,
            num_patches=self.args.patches_per_shape_per_epoch,
            patch_ratio=self.args.patch_ratio,
            on_the_fly=True  # Currently, we only support on_the_fly=True
        )

        return DataLoader(train_dset, batch_size=self.args.train_batch_size, num_workers=self.args.num_workers, pin_memory=True,
                          shuffle=True)

    def val_dataloader(self):
        # Datasets and loaders
        val_dset = PointCloudDataset(
            root=self.args.dataset_root,
            dataset=self.args.dataset,
            split='test',
            resolution=self.args.resolutions[0],  # 'x0000_poisson'
            transform=standard_train_transforms(noise_std_max=self.args.val_noise, noise_std_min=self.args.val_noise,
                                                rotate=False),
        )

        return DataLoader(val_dset, batch_size=self.args.val_batch_size, num_workers=self.args.num_workers, pin_memory=True, shuffle=False)

    def training_step(self, train_batch, batch_idx):
        pcl_noisy = train_batch['pcl_noisy']
        pcl_clean = train_batch['pcl_clean']
        pcl_seeds = train_batch['seed_pnts']
        pcl_std = train_batch['pcl_std']

        loss = self.get_supervised_loss(pcl_noisy=pcl_noisy, pcl_clean=pcl_clean, pcl_seeds=pcl_seeds,
                                               pcl_std=pcl_std)
        # # Logging
        self.log('loss', loss, prog_bar=True)
        self.train_out.append(loss.item())
        return {"loss": loss, "loss_as_tensor": loss.clone().detach()}

    def validation_step(self, val_batch, batch_idx):
        pcl_clean = val_batch['pcl_clean']
        pcl_noisy = val_batch['pcl_noisy']

        all_clean = []
        all_denoised = []
        for i, data in enumerate(pcl_noisy):
            pcl_denoised = self.patch_based_denoise(data, seed_k_alpha=10)
            all_clean.append(pcl_clean[i].unsqueeze(0))
            all_denoised.append(pcl_denoised.unsqueeze(0))

        all_clean = torch.cat(all_clean, dim=0)
        all_denoised = torch.cat(all_denoised, dim=0)

        avg_chamfer = chamfer_distance_unit_sphere(all_denoised, all_clean, batch_reduction='mean')[0].item()
        self.val_out.append(avg_chamfer)
        return torch.tensor(avg_chamfer)

    def on_after_backward(self):
        # 在下面这行设置断点以暂停执行
        pass


    def on_train_epoch_end(self):
        if self.train_out:
            loss_all = sum(self.train_out) / len(self.train_out)
            self.console_logger.info(f'INFO: Current epoch training loss: {loss_all:.6f}')
            self.log('train_epoch_loss', loss_all, sync_dist=True)
            self.train_out.clear()  # 清空列表以备下次训练阶段使用
        else:
            if self.trainer.is_global_zero:
                self.console_logger.info('INFO: No training outputs to process.')

    def on_validation_epoch_end(self):
        if self.val_out:
            val_outs = torch.tensor(self.val_out, device=self.device)
            val_loss_all = val_outs.mean()

            self.console_logger.info(f'INFO: Current epoch validation loss: {val_loss_all:.6f}')
            self.log('val_loss', val_loss_all, sync_dist=True)
            self.val_out.clear()  # 清空列表以备下次验证阶段使用
        else:
            if self.trainer.is_global_zero:
                self.console_logger.info('INFO: No validation outputs to process.')

    def curr_iter_add_noise(self, pcl_clean, noise_std):
        new_pcl_clean = pcl_clean + torch.randn_like(pcl_clean) * noise_std.unsqueeze(1).unsqueeze(2)
        return new_pcl_clean.float()





    def get_supervised_loss(self, pcl_noisy, pcl_clean, pcl_seeds, pcl_std):
        """
            Denoising score matching in a stage-wise manner.
    """
        B, N_noisy, N_clean, d = pcl_noisy.size(0), pcl_noisy.size(1), pcl_clean.size(1), pcl_noisy.size(2)
        losses = []
        device = pcl_noisy.device

        pcl_seeds_1 = pcl_seeds.repeat(1, N_noisy, 1)
        pcl_noisy = pcl_noisy - pcl_seeds_1
        pcl_seeds_2 = pcl_seeds.repeat(1, N_clean, 1)
        pcl_clean = pcl_clean - pcl_seeds_2
         # 初始化路径索引字典
        path_indices = {4: [], 3: [], 2: [], 1: []}
        #current_pcl_input = pcl_noisy


        with torch.no_grad():
            for b in range(B):
                sample_pcl = pcl_noisy[b:b+1]  # (1, N, 3)
                rho, _ = self.scale_net.feature_nets[0](sample_pcl, None)
                rho_value = rho.item()

                # 决策起始层数
                start_layer = get_layer_depth(rho_value, self.L, self.N_min, self.gamma)
                path_indices[start_layer].append(b)
       # print(f"初始分配: {path_indices}")  # 调试信息

        # 当前处理的点云状态
        current_pcls = pcl_noisy.clone()  # (B, N, 3)

        total_loss = 0.0
        step = 0
        max_steps = self.L

        while step < max_steps and any(len(indices) > 0 for indices in path_indices.values()):
            step_losses = []

            # 从高层到低层依次处理
            for layer in [4, 3, 2, 1]:
                if len(path_indices[layer]) == 0:
                    continue

                # 获取当前层需要处理的样本索引
                current_indices = path_indices[layer]
                n_samples = len(current_indices)
                # 提取对应的点云数据
                batch_current_pcls = current_pcls[current_indices]  # (n_samples, N, 3)
                batch_clean_pcls = pcl_clean[current_indices]       # (n_samples, N, 3)
                batch_std = pcl_std[current_indices]                # (n_samples,)

                # 准备特征和偏移
                feat = batch_current_pcls.view(n_samples * N_noisy, -1)[:, 3:].to(device)  # (n_samples*N, 0)
                # 修正：累积偏移量
                offset = torch.tensor([(i + 1) * N_noisy for i in range(n_samples)], dtype=torch.int32).to(device)

                # 使用对应层的模块进行处理
                module_idx = layer - 1  # 转换为0-based索引
                pred_disp = self.feature_nets[module_idx](batch_current_pcls, feat, offset)
                pred_pcls = batch_current_pcls + pred_disp
                # 计算目标点云
                if layer > 1:  # 不是最后一层
                    noise_levels = batch_std / (self.noise_decay ** step)
                    target_pcls = self.curr_iter_add_noise(batch_clean_pcls, noise_levels)
                else:  # 最后一层，直接使用干净点云
                    target_pcls = batch_clean_pcls
                               # 计算损失
                # KNN找最近邻
                _, _, clean_pts = pytorch3d.ops.knn_points(
                    batch_current_pcls,  # (n_samples, N, 3)
                    target_pcls,         # (n_samples, N, 3)
                    K=1,
                    return_nn=True,
                )
                clean_nbs = clean_pts.view(n_samples, N_noisy, d)  # (n_samples, N, 3)
                clean_nbs = clean_nbs - batch_current_pcls

                # 位移损失
                dist_loss = ((pred_disp - clean_nbs)**2).sum(dim=-1).mean()

                # Chamfer距离损失
                cd_loss = calc_cd_like_InfoV2(pred_pcls, target_pcls).mean()

                # 组合损失
                layer_loss = cd_loss + dist_loss
                step_losses.append(layer_loss)

                # 更新当前点云状态
                for i, idx in enumerate(current_indices):
                    current_pcls[idx] = pred_pcls[i].detach()

                # 清空当前层的索引
                path_indices[layer] = []

                # 如果不是最后一层，需要重新评估并分配路径
                if layer > 1:
                    # 评估处理后的点云
                    with torch.no_grad():
                        for i, idx in enumerate(current_indices):
                            sample_pcl = current_pcls[idx:idx+1]  # (1, N, 3)
                            rho, _ = self.scale_net.feature_nets[0](sample_pcl, None)
                            rho_value = rho.item()

                            # 决策下一步的层数
                            next_layer = get_layer_depth(rho_value, layer-1, self.N_min, self.gamma)

                            # 将样本索引添加到对应的路径
                            if next_layer in path_indices:
                                path_indices[next_layer].append(idx)

            # 累加当前步骤的损失
            if step_losses:
                total_loss += torch.stack(step_losses).sum()

            step += 1

        # 返回平均损失
        return total_loss / B


    def patch_based_denoise(self, pcl_noisy, patch_size=1000, seed_k=5, seed_k_alpha=10):
        """
        Args:
            pcl_noisy:  Input point cloud, (N, 3)
            num_modules_to_use: Number of feature network modules to use for denoising
        """
        assert pcl_noisy.dim() == 2, 'The shape of input point cloud must be (N, 3).'
        N, d = pcl_noisy.size()
        pcl_noisy = pcl_noisy.unsqueeze(0)  # (1, N, 3)
        num_patches = int(seed_k * N / patch_size)
        seed_pnts, _ = farthest_point_sampling(pcl_noisy, num_patches)
        patch_dists, point_idxs_in_main_pcd, patches = pytorch3d.ops.knn_points(seed_pnts, pcl_noisy, K=patch_size,
                                                                                return_nn=True)
        patches = patches[0]  # (N, K, 3)

        # Patch stitching preliminaries
        seed_pnts_1 = seed_pnts.squeeze().unsqueeze(1).repeat(1, patch_size, 1)
        patches = patches - seed_pnts_1
        patch_dists, point_idxs_in_main_pcd = patch_dists[0], point_idxs_in_main_pcd[0]
        patch_dists = patch_dists / patch_dists[:, -1].unsqueeze(1).repeat(1, patch_size)

        all_dists = torch.full(
            (num_patches, N), 1e10, device=pcl_noisy.device
        )
        all_dists = list(all_dists)
        patch_dists, point_idxs_in_main_pcd = list(patch_dists), list(point_idxs_in_main_pcd)

        for all_dist, patch_id, patch_dist in zip(all_dists, point_idxs_in_main_pcd, patch_dists):
            all_dist[patch_id] = patch_dist

        all_dists = torch.stack(all_dists, dim=0)
        weights = torch.exp(-1 * all_dists)

        best_weights, best_weights_idx = torch.max(weights, dim=0)
        patches_denoised = []

        # Denoising
        i = 0
        patch_step = int(N / (seed_k_alpha * patch_size))
        assert patch_step > 0, "Seed_k_alpha needs to be decreased to increase patch_step!"
        while i < num_patches:
            # print("Processed {:d}/{:d} patches.".format(i, num_patches))
            curr_patches = patches[i:i + patch_step]  # [1, 1000, 3]


            patches_denoised_temp = self.denoise_langevin_dynamics(curr_patches)

            patches_denoised.append(patches_denoised_temp)
            i += patch_step

        patches_denoised = torch.cat(patches_denoised, dim=0)
        patches_denoised = patches_denoised + seed_pnts_1

        # Patch stitching
        pcl_denoised = [patches_denoised[patch][point_idxs_in_main_pcd[patch] == pidx_in_main_pcd] for
                        pidx_in_main_pcd, patch in enumerate(best_weights_idx)]

        pcl_denoised = torch.cat(pcl_denoised, dim=0)

        while pcl_denoised.shape[0] != N:
            pcl_denoised = torch.cat((pcl_denoised, pcl_denoised[pcl_denoised.shape[0]-1].unsqueeze(0)), dim=0)
            print(f'pcl_denoised.shape ===> {pcl_denoised.shape}')  #

        return pcl_denoised


    def denoise_langevin_dynamics(self, patches):
        """
        基于动态路由的Langevin动力学去噪推理
        Args:
            patches: (B, N, 3) 多个patch，已经是标准化后的数据
        """
        B, N, d = patches.size()
        device = patches.device

        with torch.no_grad():
            for i in range(self.num_modules):
                self.feature_nets[i].eval()

            # 初始化路径索引字典
            path_indices = {4: [], 3: [], 2: [], 1: []}

            # 首先评估所有patch的初始ρ值，决定起始层
            for b in range(B):
                sample_patch = patches[b:b+1]  # (1, N, 3)
                rho, _ = self.scale_net.feature_nets[0](sample_patch, None)
                rho_value = rho.item()

                # 决策起始层数
                start_layer = get_layer_depth(rho_value, self.L, self.N_min, self.gamma)
                path_indices[start_layer].append(b)

            # 当前处理的patch状态
            current_patches = patches.clone()  # (B, N, 3)

            step = 0
            max_steps = self.L

            while step < max_steps and any(len(indices) > 0 for indices in path_indices.values()):
                # 从高层到低层依次处理
                for layer in [4, 3, 2, 1]:
                    if len(path_indices[layer]) == 0:
                        continue

                    current_indices = path_indices[layer].copy()
                    path_indices[layer] = []  # 清空当前层

                    if len(current_indices) == 0:
                        continue

                    # 批量处理当前层的patches
                    layer_patches = current_patches[current_indices]  # (n_layer, N, 3)
                    n_layer = len(current_indices)

                    # 准备特征和偏移
                    layer_feat = layer_patches.view(n_layer * N, -1)[:, 3:].to(device)  # [n_layer*N, 0]
                    layer_offset = torch.tensor(np.array([(i + 1) * N for i in range(n_layer)]), dtype=torch.int32).to(device)

                    # 使用对应层的特征网络
                    pred_disp = self.feature_nets[layer-1](layer_patches, layer_feat, layer_offset)

                    # 更新patches
                    for i, idx in enumerate(current_indices):
                        current_patches[idx] = layer_patches[i] + pred_disp[i]

                    # 如果不是最后一层，评估处理后的patches决定下一步
                    if layer > 1:
                        for i, idx in enumerate(current_indices):
                            sample_patch = current_patches[idx:idx+1]  # (1, N, 3)
                            rho, _ = self.scale_net.feature_nets[0](sample_patch, None)
                            rho_value = rho.item()

                            # 决策下一步的层数，最大层数限制为当前层数
                            next_layer = get_layer_depth(rho_value, layer-1, self.N_min, self.gamma)

                            # 将样本索引添加到对应的路径
                            if next_layer in path_indices:
                                path_indices[next_layer].append(idx)

                step += 1

        return current_patches
