import os
import sys
from pathlib import Path
abs_path = str(Path(__file__).parents[0].absolute())
sys.path+=[f'{abs_path}/NFS', f'{abs_path}/smirk']

from tqdm import tqdm
import pickle
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
import torch.nn.functional as F
import random
import cv2

from smirk.src.FLAME.FLAME import FLAME
from smirk.src.smirk_encoder import SmirkEncoder
import smirk.src.utils.masking as masking_utils

from NFS.models.decoder import DiffusionNetDecoder
from NFS.models.encoder import BaseDiffusionNetEncoder, VQSkinEncoder
from NFS.utils import calc_norm_torch
from NFS.utils.matplotlib_rnd import plot_image_array, plot_image_array_seg
from util.parser_utils import parse_yaml, Options
from dataloader import load_dataloaders

from pytorch3d.ops import laplacian

# @staticmethod
def set_seed(opts):
    # set seed
    torch.manual_seed(opts.seed)
    torch.cuda.manual_seed(opts.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(opts.seed)
    random.seed(opts.seed)       

class Trainer():
    def __init__(self, cfg):
        super().__init__()

        self.config = cfg
        self.device = cfg.device
        self.in_key = self.config.train.feature_type
        self.out_key= self.config.train.out_type        
        self.exp_dim = self.config.arch.num_expression
        self.id_dim = self.config.train.id_dim
        self.seg_dim = self.config.train.seg_dim
        self.vqvae_dim = self.config.train.vqvae_dim
        
        in_shape_dict = {'cents&norms':6, 'cents':3, 'cents&norms&seg':7}
        out_shape_dict = {'vert': 3, 'disp': 3, 'jacob': 9}

        self.mesh_id_encoder = BaseDiffusionNetEncoder(
            in_shape=in_shape_dict[self.in_key],
            pre_computes=None,
            out_shape=self.id_dim,
        ).to(self.device)

        self.mesh_skin_encoder2 = VQSkinEncoder(
            in_shape=in_shape_dict[self.in_key],
            out_shape=self.vqvae_dim,
            K=512,
            beta=0.25,
            hid_shape=256
        )

        self.mesh_decoder3 = DiffusionNetDecoder(
            in_dim=in_shape_dict[self.in_key],
            id_dim=self.id_dim,
            exp_dim=self.exp_dim+3+2,
            seg_dim=self.vqvae_dim, # VQ-VAE
            window_size=self.config.train.window_size,
            out_shape=out_shape_dict[self.out_key]
        ).to(self.device)
            
        self.smirk_encoder = SmirkEncoder(
            n_exp=self.config.arch.num_expression, # 50
            n_shape=self.config.arch.num_shape # 300
        ).to(self.device)

        # ------------------- FLAME model ------------------ #
        BASEPATH='./smirk/assets'
        self.flame = FLAME(
            base_path=BASEPATH,
            n_exp=self.config.arch.num_expression,
            n_shape=self.config.arch.num_shape
        ).to(self.device)

        self.flame_std = np.load("util/mesh/standardization.npy", allow_pickle=True).item()
        for k in self.flame_std.keys():
            self.flame_std[k]=torch.tensor(self.flame_std[k])#.to(self.device)
        
        # --------- setup flame masks for sampling --------- #
        self.face_probabilities = masking_utils.load_probabilities_per_FLAME_triangle(base_path=BASEPATH)

        if self.config.continue_ckpt:
            self.load_ckpt()

        self.triplet_loss = torch.nn.TripletMarginLoss(margin=1.0, p=2, eps=1e-7)
        
    def get_parameters(self):
        param_list = [
            *self.mesh_id_encoder.parameters(), 
            *self.mesh_skin_encoder2.parameters(),
            *self.mesh_decoder3.parameters(),
        ]
        return param_list
        
    def save_ckpt(self, idx, is_best=False):
        print(f"Saving checkpoints... (is_best: {is_best} / idx: {idx})")
        if is_best:
            torch.save(self.smirk_encoder.state_dict(), f'{self.config.train.log_path}/smirk_encoder_BEST.pth')
            torch.save(self.mesh_id_encoder.state_dict(), f'{self.config.train.log_path}/mesh_id_encoder_BEST.pth')
            torch.save(self.mesh_skin_encoder2.state_dict(), f'{self.config.train.log_path}/mesh_skin_encoder_BEST.pth')
            torch.save(self.mesh_decoder3.state_dict(), f'{self.config.train.log_path}/mesh_decoder_BEST.pth')
        else:
            torch.save(self.smirk_encoder.state_dict(), f'{self.config.train.log_path}/smirk_encoder_{idx:04d}.pth')
            torch.save(self.mesh_id_encoder.state_dict(), f'{self.config.train.log_path}/mesh_id_encoder_{idx:04d}.pth')
            torch.save(self.mesh_skin_encoder2.state_dict(), f'{self.config.train.log_path}/mesh_skin_encoder_{idx:04d}.pth')
            torch.save(self.mesh_decoder3.state_dict(), f'{self.config.train.log_path}/mesh_decoder_{idx:04d}.pth')

    def eval(self):
        print("dummy")
        
    def load_ckpt(self):
        print("Loading checkpoints...")
        if self.config.ckpt_smirk != '':
            checkpoint = torch.load(self.config.ckpt_smirk)
            checkpoint_encoder = {k.replace('smirk_encoder.', ''): v for k, v in checkpoint.items() if 'smirk_encoder' in k} # checkpoint includes both smirk_encoder and smirk_generator
            print("Loaded smirk!")
        
            self.smirk_encoder.load_state_dict(checkpoint_encoder)
            self.smirk_encoder.eval()

        if self.config.ckpt_mesh_id != '':
            checkpoint = torch.load(self.config.ckpt_mesh_id)
            self.mesh_id_encoder.load_state_dict(checkpoint)
            print("Loaded mesh_id_encoder!")
            
        if self.config.ckpt_mesh_skin != '':
            checkpoint = torch.load(self.config.ckpt_mesh_skin)
            self.mesh_skin_encoder2.load_state_dict(checkpoint)
            print("Loaded mesh_skin_encoder!")
            
        if self.config.ckpt_mesh_dec != '':
            checkpoint = torch.load(self.config.ckpt_mesh_dec)
            self.mesh_decoder3.load_state_dict(checkpoint)
            print("Loaded mesh_decoder!")

    def set_train_meshAE(self):
        self.mesh_id_encoder.train()
        self.mesh_skin_encoder2.train()
        self.mesh_decoder3.train()
        
    def set_eval_meshAE(self):
        self.mesh_id_encoder.eval()
        self.mesh_skin_encoder2.eval()
        self.mesh_decoder3.eval()
        
    def compute_vqvae_loss(self, z_e, z_q, beta=0.25):
        codebook_loss   = F.mse_loss(z_q, z_e.detach())
        commitment_loss = F.mse_loss(z_e, z_q.detach())
        return codebook_loss + beta * commitment_loss

    def stage1(self, batch, is_flame=False):
        img = batch.img.to(self.device)
        past_imgs = batch.past_images.to(self.device)
        B, T, C, H, W = past_imgs.shape

        vertices = batch.vertices.to(self.device)
        past_vertices = batch.past_vertices.to(self.device)
        template = batch.template.to(self.device)
        triangles = batch.faces.to(self.device)
        gt_seg_label = batch.segment.to(self.device)

        batch_mass, batch_L, batch_evals, batch_evecs, batch_grad_X, batch_grad_Y = [], [], [], [], [], []
        for dfn_info_path in batch.dfn_info:
            dfn_info = torch.load(dfn_info_path)
            dfn_info = [_.to(self.device).float() if isinstance(_, torch.Tensor) else _ for _ in dfn_info]
            batch_mass.append(dfn_info[0])
            batch_L.append(dfn_info[1])
            batch_evals.append(dfn_info[2])
            batch_evecs.append(dfn_info[3])
            batch_grad_X.append(dfn_info[4])
            batch_grad_Y.append(dfn_info[5])
        
        batch_mass = torch.stack(batch_mass)
        batch_L = torch.stack(batch_L)
        batch_evals = torch.stack(batch_evals)
        batch_evecs = torch.stack(batch_evecs)

        # SMIRK inference --------------------------------------------------------------------------
        encoder_output = self.smirk_encoder(img)
        exp_curr = torch.cat([encoder_output['expression_params'], 
                              encoder_output['eyelid_params'], 
                              encoder_output['jaw_params']], dim=-1)        
        # ------------------------------------------------------------------------------------------
        
        exp_list = []
        for t in range(T):
            with torch.no_grad():
                out_t = self.smirk_encoder(past_imgs[:, t])
                exp_t = torch.cat([out_t['expression_params'], out_t['eyelid_params'], out_t['jaw_params']], dim=-1)
            exp_list.append(exp_t)
        exp_list.append(exp_curr)
        exp_seq = torch.stack(exp_list, dim=1)

        v_normals = calc_norm_torch(template, triangles, at='vertices')
        local_feat = torch.cat([template, v_normals], dim=-1)
        
        id_code = self.mesh_id_encoder.dfn(local_feat, mass=batch_mass, L=batch_L, evals=batch_evals, 
                                           evecs=batch_evecs, gradX=batch_grad_X, gradY=batch_grad_Y)
        
        skin_code, vq_loss, _ = self.mesh_skin_encoder2(local_feat, batch_mass=batch_mass, batch_L_val=batch_L, 
                                                        batch_evals=batch_evals, batch_evecs=batch_evecs, 
                                                        batch_gradX=batch_grad_X, batch_gradY=batch_grad_Y)

        nV = template.shape[1]
        id_code_rep = id_code.unsqueeze(1).repeat(1, nV, 1)
        exp_seq_rep = exp_seq.unsqueeze(2).repeat(1, 1, nV, 1)

        pred_output_all = self.mesh_decoder3(local_feat, exp_seq_rep, id_code_rep, skin_code,
                                             mass=batch_mass, L=batch_L, evals=batch_evals, 
                                             evecs=batch_evecs, gradX=batch_grad_X, gradY=batch_grad_Y, 
                                             faces=triangles)
        pred_output_all = pred_output_all + template.unsqueeze(1)
        pred_output = pred_output_all[:, -1, :, :]  # [B, V, 3]

        vertices_all = torch.cat([past_vertices, vertices.unsqueeze(1)], dim=1)  # [B, T+1, V, 3]

        flame_input = {
            'pose_params': torch.zeros(B, 3),
            'cam': torch.zeros(B, 3),
            'shape_params': encoder_output['shape_params'].to('cpu'),
            'expression_params': encoder_output['expression_params'].to('cpu'),
            'eyelid_params': encoder_output['eyelid_params'].to('cpu'),
            'jaw_params': encoder_output['jaw_params'].to('cpu')
        }

        flame_output = self.flame.forward(flame_input)
        fitted_flame = flame_output['vertices'][:, self.flame_std["v_idx"]]

        # ---------------- losses ---------------- #
        losses = {}
        losses["vq"] = vq_loss * self.config.loss_lambda.vq

        e0 = triangles[:, [0, 1]]
        e1 = triangles[:, [1, 2]]
        e2 = triangles[:, [2, 0]]
        edges = torch.cat([e0, e1, e2], dim=0)
        lap_mat = laplacian(vertices_all[0, 0], edges).to_dense()

        total_laplacian = 0
        for b in range(B):
            for t in range(T + 1):
                gt_v = vertices_all[b, t]
                pred_v = pred_output_all[b, t]
                gt_lap = torch.matmul(lap_mat, gt_v)
                pred_lap = torch.matmul(lap_mat, pred_v)
                total_laplacian += F.mse_loss(gt_lap, pred_lap)
        losses['laplacian'] = total_laplacian * self.config.loss_lambda.laplacian

        losses['recon'] = F.mse_loss(pred_output_all, vertices_all) * self.config.loss_lambda.recon

        mse_face = F.mse_loss(pred_output_all, vertices_all, reduction='none')
        face_mask = (gt_seg_label >= 1) & (gt_seg_label <= 17)
        face_mask = face_mask.unsqueeze(0).unsqueeze(1).unsqueeze(-1).expand(mse_face.shape)
        mse_face = (mse_face * face_mask.float()).sum() / face_mask.sum()
        losses['face_recon'] = mse_face * self.config.loss_lambda.face_recon

        total_lap_smooth = 0
        for b in range(B):
            for t in range(T + 1):
                pred_v = pred_output_all[b, t]
                pred_lap = torch.matmul(lap_mat, pred_v)
                total_lap_smooth += torch.norm(pred_lap, dim=1).mean()
        total_lap_smooth = total_lap_smooth / (B * (T + 1))
        losses['lap_smooth'] = total_lap_smooth * self.config.loss_lambda.lap_smooth

        gt_velocity = vertices_all[:, 1:, :, :] - vertices_all[:, :-1, :, :]
        pred_velocity = pred_output_all[:, 1:, :, :] - pred_output_all[:, :-1, :, :]
        losses['velocity'] = F.mse_loss(gt_velocity, pred_velocity) * self.config.loss_lambda.velocity

        gt_skin_code = F.one_hot(gt_seg_label, num_classes=gt_seg_label.max()+1).float()

        return pred_output, losses, flame_input, fitted_flame, skin_code, gt_skin_code
 

def train(cfg, is_warmup):
    flame_std = np.load("util/mesh/standardization.npy", allow_pickle=True).item()

    # set random seed
    set_seed(cfg)

    # trainer (contains model)
    trainer = Trainer(cfg)
    
    # load dataloader
    train_loader, valid_loader = load_dataloaders(
        cfg, 
        flame_model=trainer.flame.to('cpu'),
        flame_std=trainer.flame_std,
    )
    len_iter = len(train_loader)
    len_val_iter = len(valid_loader)

    logger = open(os.path.join(cfg.train.log_path, "log.txt"), 'w')
    
    logger.write(str(cfg.__dict__))
    logger.write('\n-----------------------------------------------------\n')

    optimizer = torch.optim.AdamW(
        trainer.get_parameters(), 
        lr=cfg.train.lr, 
        betas=(cfg.train.beta1, cfg.train.beta2)
    )

    # flame seg 22 version
    flame_seg = torch.from_numpy(np.load('/source/serin/Anymate/util/mesh/ict2flame_closest_seg_label_22.npy')).long()
    flame_one_hot = F.one_hot(flame_seg, num_classes=flame_seg.max()+1).float()

    BEST_loss = 100_000
    trainer.set_train_meshAE()

    train_writer = SummaryWriter(log_dir=os.path.join(cfg.train.log_path, 'vis-train'))
    valid_writer = SummaryWriter(log_dir=os.path.join(cfg.train.log_path, 'vis-valid'))

    pbar = tqdm(range(cfg.train.num_epochs))
    for epoch in pbar:
        for idx, batch in enumerate(train_loader):
            optimizer.zero_grad()
            pred_output, losses, _, fitted_flame, skin_code, gt_skin_code = trainer.stage1(batch)

            loss = 0
            for key, value in losses.items():
                loss += value
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainer.get_parameters(), max_norm=1.0) # gradient clipping
            optimizer.step()

            train_writer.add_scalar('Loss', loss.item(), epoch * len_iter + idx)
                
            losses_str = " | ".join([f"{k}: {v.item():.4f}" for k, v in losses.items()])
            log_txt = f"[Train] {idx:4d}/{len_iter:4d} | {losses_str}"
            
            # visualize and write log
            if idx % cfg.train.visualize_every == 0:
                v_list = [
                    batch.template[0] * 5,              # GT neutral target mesh
                    batch.vertices[0] * 5,              # GT expression target mesh
                    fitted_flame[0].detach().cpu() * 5, # SMIRK fitting output
                    pred_output[0].detach().cpu() * 5,  # Pred expression target mesh
                ]
                f_list = [
                    batch.faces,
                    batch.faces,
                    flame_std['new_f'],
                    batch.faces,
                ]

                plot_image_array(
                    v_list, f_list, size=4, save=True, 
                    logdir=cfg.train.log_path+'/vis-train', 
                    name=f'train-{epoch:03d}-{idx:04d}', mode='shade'
                )

                img_np = batch.img[0].permute(1, 2, 0).cpu().numpy()
                img_np = (img_np * 255).astype(np.uint8)
                img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                cv2.imwrite(f'{cfg.train.log_path}/vis-train/train-{epoch:03d}-{idx:04d}_img.png', img_bgr)
                logger.write(log_txt)
                
            # description on tqdm progress bar
            pbar.set_description(log_txt)  

        # validation loop --------------------------------------------------------------- #
        if epoch % cfg.train.log_losses_every == 0:
            vbar = tqdm(enumerate(valid_loader))
            loss_v = 0
            trainer.set_eval_meshAE()
            for jdx, batch_val in vbar:
                with torch.no_grad():
                    pred_output, losses, _, fitted_flame, skin_code, gt_skin_code = trainer.stage1(batch)

                loss = 0
                for key, value in losses.items():
                    loss += value

                losses_str = " | ".join([f"{k}: {v.item():.4f}" for k, v in losses.items()])
                log_txt = f"[Valid] {idx:4d}/{len_iter:4d} | {losses_str}\n"
                loss_v+=loss
                
                # visualize and write log
                if jdx % cfg.train.visualize_every == 0:
                    v_list = [
                        batch_val.template[0] * 5,          # GT neutral target mesh
                        batch_val.vertices[0] * 5,          # GT expression target mesh
                        fitted_flame[0].detach().cpu() * 5, # SMIRK fitting output
                        pred_output[0].detach().cpu() * 5,  # Pred expression target mesh
                    ]
                    f_list = [
                        batch_val.faces,
                        batch_val.faces,
                        flame_std['new_f'],
                        batch_val.faces,
                    ]
            
                    plot_image_array(
                        v_list, f_list, size=4, save=True, 
                        logdir=cfg.train.log_path+'/vis-valid', 
                        name=f'valid-{epoch:03d}-{jdx:04d}', mode='shade'
                    )

                    img_np = batch_val.img[0].permute(1, 2, 0).cpu().numpy()
                    img_np = (img_np * 255).astype(np.uint8)
                    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(f'{cfg.train.log_path}/vis-valid/valid-{epoch:03d}-{jdx:04d}_img.png', img_bgr)
                    logger.write(log_txt)

                # description on tqdm progress bar
                vbar.set_description(log_txt)
                
            loss_v = loss_v/len_val_iter
            valid_writer.add_scalar('Loss', loss_v.item(), epoch)

            if loss_v < BEST_loss:
                BEST_loss = loss_v
                log_txt=f"[Valid][{idx:04d}/{len_val_iter:04d}] BEST loss: {BEST_loss}"
                logger.write(log_txt)
                print(log_txt)
                trainer.save_ckpt(idx, is_best=True)
                
            trainer.set_train_meshAE()
        # ------------------------------------------------------------------------------- #
        
        if epoch % cfg.train.save_every == 0 and epoch != 0:
            # save interval
            trainer.save_ckpt(epoch)
            
        if epoch == len(pbar) - 1:
            # save last
            trainer.save_ckpt(epoch + 1)


if __name__=="__main__":
    args = Options() # get argparse
    cfg = parse_yaml(args) # get yaml and merge with argparse
    
    import datetime
    now = datetime.datetime.now()
    now = now.strftime("%Y-%m-%d-%H-%M-%S")
    cfg.train.log_path=os.path.join(cfg.train.log_path,now)
    os.makedirs(cfg.train.log_path, exist_ok=True)
    os.makedirs(cfg.train.log_path+'/vis-train', exist_ok=True)
    os.makedirs(cfg.train.log_path+'/vis-valid', exist_ok=True)
    
    train(cfg, False) # stage 1