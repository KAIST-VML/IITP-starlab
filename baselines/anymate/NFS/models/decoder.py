import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
sys.path.append('/source/serin/Anymate/NFS/models')
from encoder import BaseDiffusionNetEncoder

from pathlib import Path
abs_path = str(Path(__file__).parents[1].absolute())
sys.path+=[abs_path, f'{abs_path}/third_party/diffusion-net/src']
import diffusion_net

class BaseDecoder(nn.Module):
    """
    Decoder from NFR
    """
    def __init__(self, 
                 in_dim, 
                 hid_dim=128, 
                 num_gn=32, 
                 num_layer=6,
                 out_shape=9, 
                 act='relu'):
        super(BaseDecoder, self).__init__()
        
        if act == 'none':
            self.act = lambda x: x
        elif act == 'relu':
            self.act = nn.ReLU()
        elif act == 'lrelu':
            self.act = nn.LeakyReLU()
        
        self.linears = [nn.Linear(in_dim, hid_dim, bias=False)]
        for _ in range(num_layer):
            self.linears.append(nn.Linear(hid_dim, hid_dim, bias=False))

        # Linear layers
        self.linears = nn.ModuleList(self.linears)
        
        # GROUP NORMs ## Input: (N,C,∗) 
        self.gns = [nn.GroupNorm(num_gn, hid_dim) for _ in range(len(self.linears))]
        self.gns = nn.ModuleList(self.gns)
        
        self.linear_out = nn.Linear(hid_dim, out_shape)

    def forward(self, x):
        """
            x (torch.tensor) [B, N, C]: input
            out (torch.tensor)
        """
        out = x
        for i in range(len(self.linears)):
            out = self.linears[i](out)
            out = torch.transpose(self.act(self.gns[i](torch.transpose(out, -1, -2))), -1, -2)
        out = self.linear_out(out)
        return out
    
# For Anymate
class SkinningDecoder(nn.Module):
    def __init__(self, 
                 in_dim,
                 id_dim=100,
                 exp_dim=128,
                 seg_dim=20,
                 hid_dim=256, 
                 num_layer=6,
                 num_gn=32, 
                 out_shape=9, 
                 act='relu',
                 exclude_MLP=False,
                ):
        super().__init__()
        self.out_shape = out_shape
        self.in_dim = in_dim

        self.seg_dim = seg_dim
        self.exclude_MLP = exclude_MLP
        
        if act == 'none':
            self.act = lambda x: x
        elif act == 'relu':
            self.act = nn.ReLU()
        elif act == 'lrelu':
            self.act = nn.LeakyReLU()
        
        self.linears = [nn.Linear(in_dim + exp_dim + id_dim, hid_dim, bias=False)]
        for _ in range(num_layer):
            self.linears.append(nn.Linear(hid_dim, hid_dim, bias=False))
                    
        # Linear layers
        self.linears = nn.ModuleList(self.linears)
        
        # GROUP NORMs
        self.gns = [nn.GroupNorm(num_gn, hid_dim) for _ in range(len(self.linears))]
        self.gns = nn.ModuleList(self.gns)
        
        self.linear_out = nn.Linear(hid_dim, out_shape)
        
        skinning_layer = [
            nn.Linear(seg_dim, exp_dim, bias=True),
            # self.act,
            # nn.Linear(hid_dim, hid_dim, bias=False),
            # self.act,
            # nn.Linear(hid_dim, exp_dim, bias=False),
        ]

        # NFS용 temp!
        skinning_layer = [
            nn.Linear(seg_dim, exp_dim, bias=True),
            self.act,
            nn.Linear(hid_dim, hid_dim, bias=False),
            self.act,
            nn.Linear(hid_dim, exp_dim, bias=False),
        ]

        self.skinning_layer = nn.Sequential(*skinning_layer)

    ## skinning
    def apply_skinning(self, exp_code, seg_code):
        skinning_weight = self.skinning_layer(seg_code) # [B, V, exp]
        # skinning_weight = F.softmax(skinning_weight, dim=-1)
        # masking and amplify relevent expression 
        import pdb;pdb.set_trace()
        focused_exp = skinning_weight * exp_code
        return focused_exp
    
    def forward(self, x, exp_code, id_code, seg_code, eps=1e-12):
        """batch is 1, V = number of vertices

        Args
        ----
            x: (torch.tensor) [B, V, C]: input mesh vertex/face features
            exp_code: (torch.tensor) [B, exp]
            id_code: (torch.tensor) [B, 1, ID]
            seg_code: (torch.tensor) [B, V, S]: input mesh vertex/face segments

        Returns
        -------
            out: (torch.tensor)
        """
        focused_exp = self.apply_skinning(exp_code, seg_code) # [B, V, exp]
        
        out = torch.cat([x, focused_exp, id_code], dim=-1) #[B, V, C+exp+ID]
        
        for i in range(len(self.linears)):
            tmp = self.linears[i](out) # [B, V, hid_dim]
            out = torch.transpose(self.act(self.gns[i](torch.transpose(tmp, -1, -2))), -1, -2)
        out = self.linear_out(out)
        
        return out # [B, V, 3]


# For NFS
# class SkinningDecoder(nn.Module):
#     def __init__(self, 
#                  in_dim,
#                  id_dim=100,
#                  exp_dim=128,
#                  seg_dim=20,
#                  hid_dim=256, 
#                  num_layer=6,
#                  num_gn=32, 
#                  out_shape=9, 
#                  act='relu',
#                  exclude_MLP=False,
#                 ):
#         super().__init__()
#         self.out_shape = out_shape
#         self.in_dim = in_dim

#         self.seg_dim = seg_dim
#         self.exclude_MLP = exclude_MLP
        
#         if act == 'none':
#             self.act = lambda x: x
#         elif act == 'relu':
#             self.act = nn.ReLU()
#         elif act == 'lrelu':
#             self.act = nn.LeakyReLU()
        
#         self.linears = [nn.Linear(in_dim + exp_dim + id_dim, hid_dim, bias=False)]
#         for _ in range(num_layer):
#             self.linears.append(nn.Linear(hid_dim, hid_dim, bias=False))
                    
#         # Linear layers
#         self.linears = nn.ModuleList(self.linears)
        
#         # GROUP NORMs
#         self.gns = [nn.GroupNorm(num_gn, hid_dim) for _ in range(len(self.linears))]
#         self.gns = nn.ModuleList(self.gns)
        
#         self.linear_out = nn.Linear(hid_dim, out_shape)
        
#         skinning_layer = [
#             nn.Linear(seg_dim, hid_dim, bias=False),
#             self.act,
#             nn.Linear(hid_dim, hid_dim, bias=False),
#             self.act,
#             nn.Linear(hid_dim, exp_dim, bias=False),
#         ]
#         self.skinning_layer = nn.Sequential(*skinning_layer)

#     ## skinning
#     def apply_skinning(self, exp_code, seg_code):
#         skinning_weight = self.skinning_layer(seg_code) # [B, V, exp]
        
#         # masking and amplify relevent expression 
#         focused_exp = skinning_weight * exp_code
#         return focused_exp
    
#     def forward(self, x, exp_code, id_code, seg_code, eps=1e-12):
#         """batch is 1, V = number of vertices

#         Args
#         ----
#             x: (torch.tensor) [B, V, C]: input mesh vertex/face features
#             exp_code: (torch.tensor) [B, exp]
#             id_code: (torch.tensor) [B, 1, ID]
#             seg_code: (torch.tensor) [1, V, S]: input mesh vertex/face segments

#         Returns
#         -------
#             out: (torch.tensor)
#         """
        
#         focused_exp = self.apply_skinning(exp_code, seg_code) # [B, V, exp]
        
#         out = torch.cat([x, focused_exp, id_code], dim=-1) #[B, V, C+exp+ID]
        
#         for i in range(len(self.linears)):
#             tmp = self.linears[i](out)
#             out = torch.transpose(self.act(self.gns[i](torch.transpose(tmp, -1, -2))), -1, -2)
#         out = self.linear_out(out)
        
#         return out


class SkinningDecoder2(nn.Module):
    def __init__(self, 
                 in_dim,
                 id_dim=100,
                 exp_dim=128,
                 seg_dim=20,
                 window_size=1,
                 hid_dim=256, 
                 num_layer=6,
                 num_gn=32, 
                 out_shape=9, 
                 act='relu',
                 exclude_MLP=False,
                ):
        super().__init__()
        self.out_shape = out_shape
        self.in_dim = in_dim
        self.seg_dim = seg_dim
        self.exclude_MLP = exclude_MLP
        self.window_size = window_size
        
        if act == 'none':
            self.act = lambda x: x
        elif act == 'relu':
            self.act = nn.ReLU()
        elif act == 'lrelu':
            self.act = nn.LeakyReLU()
        
        self.linears = [nn.Linear(in_dim + window_size * exp_dim + id_dim, hid_dim, bias=False)]
        for _ in range(num_layer):
            self.linears.append(nn.Linear(hid_dim, hid_dim, bias=False))
                    
        # Linear layers
        self.linears = nn.ModuleList(self.linears)
        
        # GROUP NORMs / TODO: layer norm 이나 instance norm으로 바꿔보기
        self.gns = [nn.GroupNorm(num_gn, hid_dim) for _ in range(len(self.linears))]
        self.gns = nn.ModuleList(self.gns)
        
        self.linear_out = nn.Linear(hid_dim, out_shape * window_size)
        
        skinning_layer = [
            nn.Linear(seg_dim, exp_dim, bias=True),
        ]
        self.skinning_layer = nn.Sequential(*skinning_layer)

    ## skinning
    def apply_skinning(self, exp_code, seg_code):
        skinning_weight = self.skinning_layer(seg_code) # [B, V, exp]
        # skinning_weight = F.softmax(skinning_weight, dim=-1)
        # masking and amplify relevent expression 
        focused_exp = skinning_weight * exp_code
        return focused_exp
    
    def forward(self, x, exp_code, id_code, seg_code, eps=1e-12):
        """
        x: [B, V, 6]
        exp_code: [B, T, V, 55]
        id_code: [B, V, 128]
        seg_code: [B, V, 20]
        """

        B, F, V, exp_dim = exp_code.shape
        #seg_code = seg_code.permute(0, 2, 1) # only for VQ-VAE!!!
        seg_code = seg_code.expand(B, V, -1) # [B, V, exp_dim]

        focused_exp_list = []
        for f in range(F):
            exp = exp_code[:, f] # [B, V, exp_dim]
            focused_exp = self.apply_skinning(exp, seg_code)
            focused_exp_list.append(focused_exp)
        focused_exp = torch.cat(focused_exp_list, dim=-1) # [B, V, T*exp_dim]
        
        out = torch.cat([x, focused_exp, id_code], dim=-1) # [B, V, C+T*exp+ID]
        
        for i in range(len(self.linears)):
            tmp = self.linears[i](out)
            out = torch.transpose(self.act(self.gns[i](torch.transpose(tmp, -1, -2))), -1, -2) # gn 안쓰면 transpose 할 필요 X
        out = self.linear_out(out) # [B, V, 3*T]

        out = out.view(B, V, F, self.out_shape)
        out = out.permute(0, 2, 1, 3)
        
        return out # [B, T, V, 3]


class SkinningDecoder3(nn.Module):
    def __init__(self, 
                 in_dim,
                 id_dim=100,
                 exp_dim=128,
                 seg_dim=20,
                 window_size=1,
                 hid_dim=256, 
                 num_layer=6,
                 out_shape=9, 
                 act='relu',
                 exclude_MLP=False,
                ):
        super().__init__()
        self.out_shape = out_shape
        self.in_dim = in_dim
        self.seg_dim = seg_dim
        self.exclude_MLP = exclude_MLP
        self.window_size = window_size

        if act == 'none':
            self.act = lambda x: x
        elif act == 'relu':
            self.act = nn.ReLU()
        elif act == 'lrelu':
            self.act = nn.LeakyReLU()

        self.linears = [nn.Linear(in_dim + window_size * exp_dim + id_dim, hid_dim, bias=False)]
        for _ in range(num_layer):
            self.linears.append(nn.Linear(hid_dim, hid_dim, bias=False))
                    
        # Linear layers
        self.linears = nn.ModuleList(self.linears)

        # Instance Norm
        self.ins = [nn.InstanceNorm1d(hid_dim, affine=True) for _ in range(len(self.linears))]
        self.ins = nn.ModuleList(self.ins)

        self.linear_out = nn.Linear(hid_dim, out_shape * window_size)

        skinning_layer = [
            nn.Linear(seg_dim, exp_dim, bias=True),
        ]
        self.skinning_layer = nn.Sequential(*skinning_layer)

    def apply_skinning(self, exp_code, seg_code):
        skinning_weight = self.skinning_layer(seg_code)  # [B, V, exp_dim]
        focused_exp = skinning_weight * exp_code
        return focused_exp

    def forward(self, x, exp_code, id_code, seg_code, eps=1e-12):
        """
        x: [B, V, 6]
        exp_code: [B, T, V, 55]
        id_code: [B, V, 128]
        seg_code: [B, V, 20]
        """

        B, F, V, exp_dim = exp_code.shape
        seg_code = seg_code.permute(0, 2, 1) # only for VQ-VAE!!!
        #seg_code = seg_code.expand(B, V, -1) # [B, V, exp_dim]

        focused_exp_list = []
        for f in range(F):
            exp = exp_code[:, f] # [B, V, exp_dim]
            focused_exp = self.apply_skinning(exp, seg_code)
            focused_exp_list.append(focused_exp)
        focused_exp = torch.cat(focused_exp_list, dim=-1) # [B, V, T*exp_dim]
        
        out = torch.cat([x, focused_exp, id_code], dim=-1) # [B, V, C+T*exp+ID]
        
        for i in range(len(self.linears)):
            tmp = self.linears[i](out)
            out = torch.transpose(self.act(self.ins[i](torch.transpose(tmp, -1, -2))), -1, -2) 
        out = self.linear_out(out) # [B, V, 3*T]

        out = out.view(B, V, F, self.out_shape)
        out = out.permute(0, 2, 1, 3)
        
        return out # [B, T, V, 3]

class SkinningDecoder4(nn.Module):
    def __init__(self, 
                 in_dim,
                 id_dim=100,
                 exp_dim=128,
                 seg_dim=20,
                 window_size=1,
                 hid_dim=256, 
                 num_layer=6,
                 num_gn=32, 
                 out_shape=9, 
                 act='relu',
                 exclude_MLP=False,
                ):
        super().__init__()
        self.out_shape = out_shape
        self.in_dim = in_dim
        self.seg_dim = seg_dim
        self.exclude_MLP = exclude_MLP
        self.window_size = window_size
        
        if act == 'none':
            self.act = lambda x: x
        elif act == 'relu':
            self.act = nn.ReLU()
        elif act == 'lrelu':
            self.act = nn.LeakyReLU()
        
        # MLP layers - seg_dim을 사용하도록 변경
        self.linears = [nn.Linear(in_dim + window_size * seg_dim + id_dim, hid_dim, bias=False)]
        for _ in range(num_layer):
            self.linears.append(nn.Linear(hid_dim, hid_dim, bias=False))
                    
        # Linear layers
        self.linears = nn.ModuleList(self.linears)
        
        # GROUP NORMs
        self.gns = [nn.GroupNorm(num_gn, hid_dim) for _ in range(len(self.linears))]
        self.gns = nn.ModuleList(self.gns)
        
        self.linear_out = nn.Linear(hid_dim, out_shape * window_size)
        
        skinning_layer = [
            nn.Linear(exp_dim, seg_dim, bias=True),
        ]
        self.skinning_layer = nn.Sequential(*skinning_layer)
    
    def apply_skinning(self, exp_code, seg_code):
        skinning_weight = self.skinning_layer(exp_code)  # [B, V, seg_dim]
        focused_seg = skinning_weight * seg_code
        return focused_seg
    
    def forward(self, x, exp_code, id_code, seg_code, eps=1e-12):
        """
        x: [B, V, 6]
        exp_code: [B, T, V, exp_dim]
        id_code: [B, V, id_dim]
        seg_code: [B, V, seg_dim]
        """
        B, F, V, exp_dim = exp_code.shape
        seg_code = seg_code.permute(0, 2, 1)
        
        focused_seg_list = []
        for f in range(F):
            exp = exp_code[:, f]  # [B, V, exp_dim]
            focused_seg = self.apply_skinning(exp, seg_code)  # [B, V, seg_dim]
            focused_seg_list.append(focused_seg)
        focused_seg = torch.cat(focused_seg_list, dim=-1)  # [B, V, T*seg_dim]
        
        out = torch.cat([x, focused_seg, id_code], dim=-1)  # [B, V, C+T*seg_dim+ID]
        
        for i in range(len(self.linears)):
            tmp = self.linears[i](out)
            out = torch.transpose(self.act(self.gns[i](torch.transpose(tmp, -1, -2))), -1, -2)
        out = self.linear_out(out)  # [B, V, 3*T]
        
        out = out.view(B, V, F, self.out_shape)
        out = out.permute(0, 2, 1, 3)
        
        return out  # [B, T, V, 3]

class DiffusionNetDecoder(nn.Module):
    def __init__(self, 
                 in_dim,
                 id_dim=100,
                 exp_dim=128,
                 seg_dim=20,
                 window_size=1,
                 hid_dim=256,
                 out_shape=3,
                ):
        super().__init__()
        self.out_shape = out_shape
        self.in_dim = in_dim
        self.exp_dim = exp_dim
        self.id_dim = id_dim
        self.seg_dim = seg_dim
        self.window_size = window_size

        # skinning network
        self.skinning_layer = nn.Sequential(
            nn.Linear(seg_dim, exp_dim, bias=True),
        )

        # diffusion decoder
        self.dfn = diffusion_net.DiffusionNet(
            C_in=in_dim + exp_dim + id_dim,
            C_out=out_shape,
            C_width=hid_dim,
            N_block=4, # TODO: 4 => 8, 16
            outputs_at='vertices',
            dropout=False
        )

    ## skinning
    def apply_skinning(self, exp_code, seg_code):
        skinning_weight = self.skinning_layer(seg_code)  # [B, V, exp_dim]
        focused_exp = skinning_weight * exp_code         # [B, V, exp_dim]
        return focused_exp

    def forward(self, local_feat, exp_seq, id_code, seg_code,
            mass=None, L=None, evals=None, evecs=None,
            gradX=None, gradY=None, faces=None):
        """
        x: [B, V, C]
        exp_seq: [B, T, V, exp_dim]
        id_code: [B, V, id_dim]
        seg_code: [B, V, seg_dim]
        precomputes: dict with keys: L, mass, evals, evecs, gradX, gradY, faces
        """
        B, T, V, _ = exp_seq.shape
        seg_code = seg_code.permute(0, 2, 1) # only for VQVAE!!!
        #seg_code = seg_code.expand(B, V, -1)  # [B, V, seg_dim]

        pred_all = []

        for t in range(T):
            exp_code = exp_seq[:, t]
            focused_exp = self.apply_skinning(exp_code, seg_code)
            frame_feat = torch.cat([local_feat, focused_exp, id_code], dim=-1)
        
            pred_disp_list = []
            for b in range(B):
                frame_feat_b = frame_feat[b].unsqueeze(0)  # [1, V, C]
                pred_disp_b = self.dfn(
                    frame_feat_b,
                    mass=mass[b].unsqueeze(0),
                    L=[L[b]],
                    evals=evals[b].unsqueeze(0),
                    evecs=evecs[b].unsqueeze(0),
                    gradX=[gradX[b]],
                    gradY=[gradY[b]],
                    faces=faces[b].unsqueeze(0)
                )
                pred_disp_list.append(pred_disp_b.squeeze(0))  # [V, 3]
        
            pred_disp = torch.stack(pred_disp_list, dim=0)
            pred_all.append(pred_disp.unsqueeze(1))
        
        pred_all = torch.cat(pred_all, dim=1)

        return pred_all

class ConcatDecoder(nn.Module):
    def __init__(self, 
                 in_dim,
                 id_dim=100,
                 exp_dim=128,
                 seg_dim=20,
                 window_size=1,
                 hid_dim=256, 
                 num_layer=6,
                 num_gn=32, 
                 out_shape=9, 
                 act='relu',
                 exclude_MLP=False):
        super().__init__()
        self.out_shape = out_shape
        self.in_dim = in_dim
        self.seg_dim = seg_dim
        self.exclude_MLP = exclude_MLP
        self.window_size = window_size
        self.exp_dim = exp_dim

        if act == 'none':
            self.act = lambda x: x
        elif act == 'relu':
            self.act = nn.ReLU()
        elif act == 'lrelu':
            self.act = nn.LeakyReLU()

        total_input_dim = in_dim + window_size * exp_dim + seg_dim + id_dim
        self.linears = [nn.Linear(total_input_dim, hid_dim, bias=False)]
        for _ in range(num_layer):
            self.linears.append(nn.Linear(hid_dim, hid_dim, bias=False))
        self.linears = nn.ModuleList(self.linears)

        self.gns = nn.ModuleList([nn.GroupNorm(num_gn, hid_dim) for _ in range(len(self.linears))])
        self.linear_out = nn.Linear(hid_dim, out_shape * window_size)

    def forward(self, x, exp_code, id_code, seg_code, eps=1e-12):
        """
        x: [B, V, 6]
        exp_code: [B, T, V, exp_dim]
        id_code: [B, V, id_dim]
        seg_code: [B, V, seg_dim]
        """
        B, T, V, _ = exp_code.shape

        # reshape exp
        exp_code = exp_code.permute(0, 2, 1, 3).reshape(B, V, T * self.exp_dim)  # [B, V, T * exp_dim]

        # if VQ-VAE encoder
        if seg_code.shape[1] != exp_code.shape[1]:
            seg_code = seg_code.permute(0, 2, 1).contiguous()
        
        out = torch.cat([x, exp_code, seg_code, id_code], dim=-1)  # [B, V, in_dim + T*exp_dim + seg_dim + id_dim]

        for i in range(len(self.linears)):
            tmp = self.linears[i](out)
            out = torch.transpose(self.act(self.gns[i](torch.transpose(tmp, -1, -2))), -1, -2)

        out = self.linear_out(out)  # [B, V, T*out_shape]
        out = out.view(B, V, T, self.out_shape).permute(0, 2, 1, 3)  # [B, T, V, out_shape]

        return out
    
class DiffusionNetConcatDecoder(nn.Module):
    def __init__(self, 
                 in_dim,
                 id_dim=100,
                 exp_dim=128,
                 seg_dim=20,
                 window_size=1,
                 hid_dim=256,
                 out_shape=3):
        super().__init__()
        self.out_shape = out_shape
        self.in_dim = in_dim
        self.exp_dim = exp_dim
        self.id_dim = id_dim
        self.seg_dim = seg_dim
        self.window_size = window_size

        # diffusion decoder
        self.dfn = diffusion_net.DiffusionNet(
            C_in=in_dim + exp_dim + seg_dim + id_dim,
            C_out=out_shape,
            C_width=hid_dim,
            N_block=4, # 4, 8
            outputs_at='vertices',
            dropout=False
        )

    def forward(self, local_feat, exp_seq, id_code, seg_code,
                mass=None, L=None, evals=None, evecs=None,
                gradX=None, gradY=None, faces=None):
        """
        local_feat: [B, V, in_dim]
        exp_seq: [B, T, V, exp_dim]
        id_code: [B, V, id_dim]
        seg_code: [B, V, seg_dim]
        """
        B, T, V, _ = exp_seq.shape

        if seg_code.shape[2] == V:
            seg_code = seg_code.permute(0, 2, 1)
        else:
            seg_code = seg_code.expand(B, V, -1)  # [B, V, seg_dim]

        pred_all = []

        for t in range(T):
            exp_code = exp_seq[:, t]  # [B, V, exp_dim]
            concat_feat = torch.cat([exp_code, seg_code], dim=-1)  # [B, V, exp_dim + seg_dim]
            frame_feat = torch.cat([local_feat, concat_feat, id_code], dim=-1)  # [B, V, total_feat]

            pred_disp = self.dfn(
                frame_feat,
                mass=mass,                  # list or batched tensor [B, V]
                L=L,                        # list of [V, V] sparse tensors
                evals=evals,                # [B, k]
                evecs=evecs,                # [B, V, k]
                gradX=gradX,                # list of [E, k] or similar
                gradY=gradY,                # list of [E, k] or similar
                faces=faces                 # [B, F, 3] or list of [F, 3]
            )  # [B, V, out_shape]

            pred_all.append(pred_disp.unsqueeze(1))  # [B, 1, V, out_shape]

        pred_all = torch.cat(pred_all, dim=1)               # [B, T, V, out_shape]
        return pred_all

class DiffusionNetDecoder_noskin(nn.Module):
    def __init__(self, 
                 in_dim,
                 id_dim=100,
                 exp_dim=128,
                 window_size=1,
                 hid_dim=256,
                 out_shape=3,
                ):
        super().__init__()
        self.out_shape = out_shape
        self.in_dim = in_dim
        self.exp_dim = exp_dim
        self.id_dim = id_dim
        self.window_size = window_size

        # diffusion decoder
        self.dfn = diffusion_net.DiffusionNet(
            C_in=in_dim + exp_dim + id_dim,
            C_out=out_shape,
            C_width=hid_dim,
            N_block=8,
            outputs_at='vertices',
            dropout=False
        )

    def forward(self, local_feat, exp_seq, id_code,
            mass=None, L=None, evals=None, evecs=None,
            gradX=None, gradY=None, faces=None):
        """
        local_feat: [B, V, in_dim]
        exp_seq: [B, T, V, exp_dim]
        id_code: [B, V, id_dim]
        precomputes: dict with keys: L, mass, evals, evecs, gradX, gradY, faces
        """
        B, T, V, _ = exp_seq.shape
        pred_all = []

        for t in range(T):
            exp_code = exp_seq[:, t]  # [B, V, exp_dim]
            frame_feat = torch.cat([local_feat, exp_code, id_code], dim=-1)  # [B, V, C]

            pred_disp_list = []
            for b in range(B):
                frame_feat_b = frame_feat[b].unsqueeze(0)  # [1, V, C]
                pred_disp_b = self.dfn(
                    frame_feat_b,
                    mass=mass[b].unsqueeze(0),
                    L=[L[b]],
                    evals=evals[b].unsqueeze(0),
                    evecs=evecs[b].unsqueeze(0),
                    gradX=[gradX[b]],
                    gradY=[gradY[b]],
                    faces=faces[b].unsqueeze(0)
                )
                pred_disp_list.append(pred_disp_b.squeeze(0))  # [V, 3]

            pred_disp = torch.stack(pred_disp_list, dim=0)  # [B, V, 3]
            pred_all.append(pred_disp.unsqueeze(1))  # [B, 1, V, 3]

        pred_all = torch.cat(pred_all, dim=1)  # [B, T, V, 3]

        return pred_all

class DiffusionNetDecoder_wfeat(nn.Module):
    def __init__(self, 
                 in_dim,
                 id_dim=100,
                 exp_dim=128,
                 seg_dim=20,
                 window_size=1,
                 hid_dim=256,
                 out_shape=3,
                 feature_block_idx=2, # 1~8
                ):
        super().__init__()
        self.out_shape = out_shape
        self.in_dim = in_dim
        self.exp_dim = exp_dim
        self.id_dim = id_dim
        self.seg_dim = seg_dim
        self.window_size = window_size
        self.feature_block_idx = feature_block_idx

        # skinning network
        self.skinning_layer = nn.Sequential(
            nn.Linear(seg_dim, exp_dim, bias=True),
        )

        # diffusion decoder
        self.dfn = diffusion_net.DiffusionNet(
            C_in=in_dim + exp_dim + id_dim,
            C_out=out_shape,
            C_width=hid_dim,
            N_block=8,
            outputs_at='vertices',
            dropout=False,
            return_intermediate=True,
        )

    ## skinning
    def apply_skinning(self, exp_code, seg_code):
        skinning_weight = self.skinning_layer(seg_code)  # [B, V, exp_dim]
        focused_exp = skinning_weight * exp_code         # [B, V, exp_dim]
        return focused_exp

    def forward(self, local_feat, exp_seq, id_code, seg_code,
            mass=None, L=None, evals=None, evecs=None,
            gradX=None, gradY=None, faces=None):
        """
        x: [B, V, C]
        exp_seq: [B, T, V, exp_dim]
        id_code: [B, V, id_dim]
        seg_code: [B, V, seg_dim]
        precomputes: dict with keys: L, mass, evals, evecs, gradX, gradY, faces
        """
        B, T, V, _ = exp_seq.shape
        seg_code = seg_code.permute(0, 2, 1) # only for VQVAE!!!
        #seg_code = seg_code.expand(B, V, -1)  # [B, V, seg_dim]

        pred_all = []
        feat_all = []

        for t in range(T):
            exp_code = exp_seq[:, t]
            focused_exp = self.apply_skinning(exp_code, seg_code)
            frame_feat = torch.cat([local_feat, focused_exp, id_code], dim=-1)
        
            pred_disp_list = []
            feat_list = []
            
            for b in range(B):
                frame_feat_b = frame_feat[b].unsqueeze(0)  # [1, V, C]
                pred_disp_b, feat_blocks = self.dfn(
                    frame_feat_b,
                    mass=mass[b].unsqueeze(0),
                    L=[L[b]],
                    evals=evals[b].unsqueeze(0),
                    evecs=evecs[b].unsqueeze(0),
                    gradX=[gradX[b]],
                    gradY=[gradY[b]],
                    faces=faces[b].unsqueeze(0)
                )
                pred_disp_list.append(pred_disp_b.squeeze(0))  # [V, 3]
                feat_list.append(feat_blocks[self.feature_block_idx].squeeze(0)) # [V, dfn_dim]
        
            pred_disp = torch.stack(pred_disp_list, dim=0)
            pred_all.append(pred_disp.unsqueeze(1))

            feat_t = torch.stack(feat_list, dim=0)
            feat_all.append(feat_t.unsqueeze(1))
        
        pred_all = torch.cat(pred_all, dim=1)
        feat_all = torch.cat(feat_all, dim=1)

        return pred_all, feat_all
    
class DiffusionNetDecoder_wfeat_noskin(nn.Module):
    def __init__(self, 
                 in_dim,
                 id_dim=100,
                 exp_dim=128,
                 window_size=1,
                 hid_dim=256,
                 out_shape=3,
                 feature_block_idx=2,
                ):
        super().__init__()
        self.out_shape = out_shape
        self.in_dim = in_dim
        self.exp_dim = exp_dim
        self.id_dim = id_dim
        self.window_size = window_size
        self.feature_block_idx = feature_block_idx

        self.dfn = diffusion_net.DiffusionNet(
            C_in=in_dim + exp_dim + id_dim,
            C_out=out_shape,
            C_width=hid_dim,
            N_block=8,
            outputs_at='vertices',
            dropout=False,
            return_intermediate=True,
        )

    def forward(self, local_feat, exp_seq, id_code,
            mass=None, L=None, evals=None, evecs=None,
            gradX=None, gradY=None, faces=None):
        B, T, V, _ = exp_seq.shape

        pred_all = []
        feat_all = []

        for t in range(T):
            exp_code = exp_seq[:, t]  # [B, V, exp_dim]
            focused_exp = exp_code    # w/o seg_code
            frame_feat = torch.cat([local_feat, focused_exp, id_code], dim=-1)

            pred_disp_list = []
            feat_list = []

            for b in range(B):
                frame_feat_b = frame_feat[b].unsqueeze(0)
                pred_disp_b, feat_blocks = self.dfn(
                    frame_feat_b,
                    mass=mass[b].unsqueeze(0),
                    L=[L[b]],
                    evals=evals[b].unsqueeze(0),
                    evecs=evecs[b].unsqueeze(0),
                    gradX=[gradX[b]],
                    gradY=[gradY[b]],
                    faces=faces[b].unsqueeze(0)
                )
                pred_disp_list.append(pred_disp_b.squeeze(0))
                feat_list.append(feat_blocks[self.feature_block_idx].squeeze(0))

            pred_disp = torch.stack(pred_disp_list, dim=0)
            pred_all.append(pred_disp.unsqueeze(1))

            feat_t = torch.stack(feat_list, dim=0)
            feat_all.append(feat_t.unsqueeze(1))

        pred_all = torch.cat(pred_all, dim=1)
        feat_all = torch.cat(feat_all, dim=1)

        return pred_all, feat_all
