import logging
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import pytorch3d.ops
from .classifyNet_nal import ScaleNet
import pytorch_lightning as pl
from datasets.pcl import *
from datasets.patch import *
from utils.misc import *
from utils.transforms import *
from models.utils import farthest_point_sampling
# 移除了 get_entropy_B 的导入，因为它不再被使用
# from models.utils import get_entropy_B
# 导入我们新的工具函数
from models.utils import calculate_rho_pow4_factor

class Classify_nal(pl.LightningModule):

    def __init__(self, args):
        super().__init__()
        self.save_hyperparameters()
        self.args = args
        # geometry
        self.frame_knn = args.frame_knn

        self.feature_nets = nn.ModuleList()
        self.console_logger = logging.getLogger('pytorch_lightning.core')
        # networks
        input_dim = 3
        z_dim = 0
        self.feature_nets.append(ScaleNet(k=self.frame_knn, input_dim=input_dim, z_dim=z_dim, embedding_dim=256, output_dim=1))
        input_dim = 3 + z_dim

        self.val_out = []
        self.train_out = []

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
                                        self.feature_nets.parameters(),
                                        lr=self.args.lr,
                                    )
        scheduler = {
                        'scheduler': ReduceLROnPlateau(optimizer, patience=self.args.sched_patience, factor=self.args.sched_factor, min_lr=self.args.min_lr),
                        'interval': 'epoch',
                        'frequency': 5,
                        'monitor': 'val_loss',
                    }
        return [optimizer], [scheduler]

    def train_dataloader(self):
        # Datasets and loaders
        train_dset = PairedPatchDataset(
            datasets=[
                PointCloudDataset(
                    root=self.args.dataset_root,
                    dataset=self.args.dataset,
                    split='train',
                    resolution=resl,
                    transform=standard_train_transforms(noise_std_max=self.args.noise_max, noise_std_min=self.args.noise_min, rotate=self.args.aug_rotate)
                ) for resl in self.args.resolutions
            ],
            split='train',
            patch_size=self.args.patch_size,
            num_patches=self.args.patches_per_shape_per_epoch,
            patch_ratio=self.args.patch_ratio,
            transform=None
        )

        return DataLoader(train_dset, batch_size=self.args.train_batch_size, num_workers=self.args.num_workers, pin_memory=True, shuffle=True)

    def val_dataloader(self):
        # Datasets and loaders
        val_dset = PointCloudDataset(
                        root=self.args.dataset_root,
                        dataset=self.args.dataset,
                        split='test',
                        resolution=self.args.resolutions[2],
                        transform=standard_train_transforms(noise_std_max=self.args.val_noise, noise_std_min=self.args.val_noise, rotate=False, scale_d=0.0),
                    )

        return DataLoader(val_dset, batch_size=self.args.val_batch_size, num_workers=self.args.num_workers, pin_memory=True, shuffle=False)


    def training_step(self, train_batch, batch_idx):
        pcl_noisy = train_batch['pcl_noisy']
        pcl_clean = train_batch['pcl_clean']
        pcl_seeds = train_batch['seed_pnts']
        pcl_std = train_batch['pcl_std']

        # Forward
        loss = self.get_supervised_loss_nn(pcl_noisy=pcl_noisy, pcl_clean=pcl_clean, pcl_seeds=pcl_seeds, pcl_std=pcl_std)

        self.log('loss', loss, prog_bar=True)
        self.train_out.append(loss)
        return {"loss": loss, "loss_as_tensor": loss.clone().detach()}

    def validation_step(self, val_batch, batch_idx):
        pcl_clean = val_batch['pcl_clean']
        pcl_noisy = val_batch['pcl_noisy']
        all_gt = []
        all_pred = []

        for i, (single_pcl_noisy, single_pcl_clean) in enumerate(zip(pcl_noisy, pcl_clean)):
            # 调用修改后的 patch_based 方法
            pre_rho, rho_gt = self.patch_based_rho(single_pcl_noisy, single_pcl_clean)
            all_gt.append(rho_gt.unsqueeze(0))
            all_pred.append(pre_rho.unsqueeze(0))

        # 计算预测值和真实值之间的平均绝对误差
        avg_abs_error = (torch.abs(torch.cat(all_gt, dim=0).squeeze() - torch.cat(all_pred, dim=0).squeeze())).mean().item()
        self.val_out.append(avg_abs_error)
        return torch.tensor(avg_abs_error)

    def on_train_epoch_end(self):
        if self.train_out:
            loss_all = torch.stack(self.train_out, dim=0)
            loss_all = loss_all.mean()
            if self.trainer.is_global_zero:
                self.console_logger.info(f'INFO: Current epoch training loss: {loss_all:.6f}')
            self.log('train_epoch_loss', loss_all, sync_dist=True)
            self.train_out.clear()
        else:
            if self.trainer.is_global_zero:
                self.console_logger.info('INFO: No training outputs to process.')

    def on_validation_epoch_end(self):
        if self.val_out:
            val_outs = torch.tensor(self.val_out, device=self.device)
            val_loss_all = val_outs.mean()
            if self.trainer.is_global_zero:
                self.console_logger.info(f'INFO: Current epoch validation loss: {val_loss_all:.6f}')
            self.log('val_loss', val_loss_all, sync_dist=True)
            self.val_out.clear()
        else:
            if self.trainer.is_global_zero:
                self.console_logger.info('INFO: No validation outputs to process.')

    def get_supervised_loss_nn(self, pcl_noisy, pcl_clean, pcl_seeds, pcl_std):
        """
        计算基于法向相关性因子 rho 的监督损失。
        Args:
            pcl_noisy:  Noisy point clouds, (B, N, 3).
            pcl_clean:  Clean point clouds, (B, M, 3). Usually, M is slightly greater than N.
        """
        # 使用 mean reduction 更为标准，对 batch size 不敏感
        mse_loss = nn.MSELoss()
        B, N_noisy, N_clean, d = pcl_noisy.size(0), pcl_noisy.size(1), pcl_clean.size(1), pcl_noisy.size(2)

        # 保持原有的中心化逻辑
        pcl_seeds_1 = pcl_seeds.repeat(1, N_noisy, 1)
        pcl_noisy_centered = pcl_noisy - pcl_seeds_1
        pcl_seeds_2 = pcl_seeds.repeat(1, N_clean, 1)
        pcl_clean_centered = pcl_clean - pcl_seeds_2

        # --- 核心修改部分：计算 Ground Truth ---

        # 确保干净点云和噪声点云点数一致，以便计算法线对应关系
        # 如果点数不同，使用KNN为每个噪声点找到最近的干净点
        if N_noisy != N_clean:
            _, _, nn_clean = pytorch3d.ops.knn_points(pcl_noisy_centered, pcl_clean_centered, K=1, return_nn=True)
            pcl_clean_matched = nn_clean.squeeze(-2) # 得到与 noisy 一一对应的 clean 点
        else:
            pcl_clean_matched = pcl_clean_centered

        # 使用新函数计算 rho 因子作为监督目标
        rho_target = calculate_rho_pow4_factor(pcl_noisy_centered, pcl_clean_matched)

        # --- 修改结束 ---

        # 网络前向传播，得到预测的 rho 值
        pre_rho, _ = self.feature_nets[0](pcl_noisy_centered, None)

        # 计算预测值和真实值之间的 MSE 损失
        loss = mse_loss(pre_rho.squeeze(), rho_target.squeeze())

        return loss

    def patch_based_rho(self, pcl_noisy, pcl_clean, patch_size=1000, seed_k=5, seed_k_alpha=10, num_modules_to_use=None):
        """
        基于 patch 的方法，用于在验证阶段预测整个点云的 rho 因子。
        函数名已从 patch_based_shang 修改为 patch_based_rho 以反映其新功能。
        Args:
            pcl_noisy:  Input point cloud, (N, 3)
        """
        assert pcl_noisy.dim() == 2, 'The shape of input point cloud must be (N, 3).'
        N, d = pcl_noisy.size()
        pcl_noisy = pcl_noisy.unsqueeze(0)  # (1, N, 3)
        pcl_clean = pcl_clean.unsqueeze(0)  # (1, N, 3)
        num_patches = int(seed_k * N / patch_size)
        seed_pnts, indices = farthest_point_sampling(pcl_noisy, num_patches)

        # 确保干净点云种子点与噪声点云一致
        seed_clean_pnts = pcl_clean[:, indices[0], :].contiguous()

        _, _, patches = pytorch3d.ops.knn_points(seed_pnts, pcl_noisy, K=patch_size, return_nn=True)
        _, _, patches_clean = pytorch3d.ops.knn_points(seed_clean_pnts, pcl_clean, K=patch_size, return_nn=True)
        patches = patches[0]    # (num_patches, K, 3)
        patches_clean = patches_clean[0]    # (num_patches, K, 3)

        # 中心化 patches
        seed_pnts_1 = seed_pnts.squeeze(0).unsqueeze(1).repeat(1, patch_size, 1)
        patches_centered = patches - seed_pnts_1
        seed_pnts_2 = seed_clean_pnts.squeeze(0).unsqueeze(1).repeat(1, patch_size, 1)
        patches_clean_centered = patches_clean - seed_pnts_2

        pre_rho_list = []

        i = 0
        patch_step = int(N / (seed_k_alpha * patch_size))
        assert patch_step > 0, "Seed_k_alpha needs to be decreased to increase patch_step!"
        while i < num_patches:
            curr_patches = patches_centered[i:i+patch_step]

            try:
                # 网络推理
                patches_rho_temp, _ = self.feature_nets[0](curr_patches, None)

            except Exception as e:
                print("="*100); print(e); print("="*100)
                print("OOM Error: Increase seed_k_alpha to decrease patch_step.")
                print("KNN Error: Increase seed_k to sample more patches for inference.")
                print("="*100)
                return
            pre_rho_list.append(patches_rho_temp)
            i += patch_step

        pre_rho = torch.cat(pre_rho_list, dim=0)

        # --- 核心修改部分：计算 Ground Truth for Validation ---

        # 计算所有 patch 的真实 rho 因子，并在点维度聚合为每个 patch 一个标量
        rho_gt = calculate_rho_pow4_factor(patches_centered, patches_clean_centered)
        rho_gt = rho_gt.mean(dim=-1, keepdim=True)

        # --- 修改结束 ---

        # 返回每个 patch 的预测 rho 和真实 rho
        return pre_rho, rho_gt
