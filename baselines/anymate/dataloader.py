import os
import glob
import random
import numpy as np
import torch
import torch.utils.data as data
from functools import partial
from tqdm import tqdm
import trimesh
import pickle
import cv2

from util.keys import mf_data_split, coma_data_split

class Dataset(data.Dataset):
    def __init__(self, cfg=None, flame_model=None, is_train=False):
        super().__init__()
        self.cfg = cfg
            
    def __len__(self):
        return self.data_len
    
class FLAME_Dataset(data.Dataset):
    def __init__(self, cfg=None, flame_model=None, flame_std=None, is_train=False):
        super().__init__()
        self.cfg = cfg
        self.data_len = 256*cfg.train.num_epochs if is_train else 256
        self.flame_model=flame_model
        
        self.flame_rand_shape_params=torch.load("/data/sihun/Anymate_data/rand_shape_params_N-128.pth")
        self.flame_rand_expression_params=torch.cat([torch.eye(50),torch.randn(206, 50)])
        self.flame_rand_jaw_params=torch.cat([torch.eye(4)[:,:3],-torch.eye(3),torch.ones(1,3),-torch.ones(1,3)])*0.5
        self.flame_rand_eyelid_params=torch.cat([torch.eye(3)[:,:2],-torch.eye(2),torch.ones(1,2),-torch.ones(1,2)])*0.5
        self.flame_std =flame_std
        
    def __len__(self):
        return self.data_len

    def get_dummy(self):
        """
            img (3,224,224): # expression frame (resized)
            template (V,3): # neutral face vertices
            vertices (V,3): # expression face vertices
            faces (T, 3): # triangle indices (face indices),
            path_to_dfn_info (str):
            segment (V,): segmentation label
        """
        # get ID number
        num = torch.randint(1,128,(1,)).item()
        
        flame_obj=trimesh.load(f"/data/sihun/Anymate_data/flame_dummy/sampled-{num:05d}.obj",process=False,maintain_order=True)
        tmp_v=torch.tensor(flame_obj.vertices).float()
        
        tmp_std = self.flame_std
        tmp_f = torch.tensor(flame_obj.faces).long()
        
        with open("util/mesh/FLAME_seg.pkl", "rb") as f:
            tmp_seg=torch.tensor(pickle.load(f)).squeeze()
        tmp_seg=tmp_seg[tmp_std["v_idx"]].argmax(-1)
        
        dfn_info=f"/data/sihun/Anymate_data/flame_dummy_precomputes/sampled-{num:05d}_dfn_info.pkl"
        
        shape_params=self.flame_rand_shape_params[num]
        expression_params=self.flame_rand_expression_params[torch.randint(1,256,(1,)).item()]
        eyelid_params=self.flame_rand_eyelid_params[torch.randint(1,self.flame_rand_eyelid_params.shape[0],(1,)).item()]
        jaw_params=self.flame_rand_jaw_params[torch.randint(1,self.flame_rand_jaw_params.shape[0],(1,)).item()]
        
        return (
            torch.rand(3,224,224), # frame image (resized)
            tmp_v,
            tmp_v,
            tmp_f,
            dfn_info,
            tmp_seg, 
            torch.zeros(3),
            shape_params,
            expression_params,
            eyelid_params,
            jaw_params,
        )
    
    def __getitem__(self, index):
        return self.get_dummy()

class Stage1_Dataset(data.Dataset):
    def __init__(self, cfg, is_train=True):
        super().__init__()
        self.cfg = cfg
        self.is_train = is_train
        
        if self.is_train:
            self.mode = 'train'
        else:
            self.mode = 'val'
        
        self.flame_std = np.load('util/mesh/standardization.npy',allow_pickle=True).item()
        with open("util/mesh/FLAME_seg.pkl", "rb") as f:
            tmp_seg=torch.tensor(pickle.load(f)).squeeze()
        #self.flame_seg = tmp_seg[self.flame_std["v_idx"]].argmax(-1) # 20 version
        self.flame_seg = torch.from_numpy(np.load('/source/serin/Anymate/util/mesh/ict2flame_closest_seg_label_22.npy')).long() # 22 version

        with open("util/mesh/MF_seg.pkl", "rb") as f:
            mf_seg=torch.tensor(pickle.load(f)).squeeze()
        #self.mf_seg = mf_seg.argmax(-1) # 20 version
        self.mf_seg = torch.from_numpy(np.load('/source/serin/Anymate/util/mesh/ict2mf_closest_seg_label_22.npy')).long() # 22 version

        self.coma_base_path = '/source/serin/Anymate/dataset/COMA'
        self.coma_mesh_path = os.path.join(self.coma_base_path, 'mesh','rescaled_to_flame')
        self.mf_base_path = '/source/serin/Anymate/dataset/Multiface'
        self.mf_mesh_path = os.path.join(self.mf_base_path, 'mesh','rescaled_to_flame')
        
        self.mf_mat = np.load('util/mesh/transform_multiface2flame.npy')
        self.coma_mat = np.load('util/mesh/transform_coma2flame.npy')
        
        
        self.coma_split = coma_data_split[self.mode] # list
        self.mf_split = mf_data_split[self.mode] # list
        
        def load_data_txt(txt_file):
            with open(txt_file, 'r') as f:
                tmp = f.readlines()
                tmp = [ line.replace('\n','') for line in tmp]
            return tmp
        
        if self.cfg.train.truncated:
            self.coma_vid_all = load_data_txt(f'util/data/coma_image_data_{self.mode}_truncated.txt')
            self.coma_anim_all= load_data_txt(f'util/data/coma_vertex_data_{self.mode}_truncated.txt')
            self.mf_vid_all = load_data_txt(f'util/data/mf_image_data_{self.mode}_truncated.txt')
            self.mf_anim_all = load_data_txt(f'util/data/mf_vertex_data_{self.mode}_truncated.txt')
        else:
            self.coma_vid_all = load_data_txt(f'util/data/coma_image_data_{self.mode}.txt')
            self.coma_anim_all= load_data_txt(f'util/data/coma_vertex_data_{self.mode}.txt')
            self.mf_vid_all = load_data_txt(f'util/data/mf_image_data_{self.mode}.txt')
            self.mf_anim_all = load_data_txt(f'util/data/mf_vertex_data_{self.mode}.txt')
        
        self.len_vid_all = len(self.coma_vid_all) + len(self.mf_vid_all)
        self.len_anim_all = len(self.coma_anim_all) + len(self.mf_anim_all)

        assert self.len_vid_all == self.len_anim_all, "video and animation length mismatch!"

        self.len_mf = len(self.mf_vid_all)
        self.len_coma = len(self.coma_vid_all)

    def __len__(self):
        return self.len_anim_all
    
    def write_all_data_as_txt(self):
        logger = open(f"util/data/mf_vertex_data_{self.mode}.txt", 'w')
        for id_name in self.mf_split:
            vtx_path = sorted(glob.glob(os.path.join(f'{self.mf_base_path}/ROM/{self.mode}', 'vertices_npy', id_name, '*.npy')))
            for path in vtx_path:
                path = path.replace('.npy', '')
                len_path_npys = len(glob.glob(os.path.join(path,'*.npy')))
                logger.write(f'{len_path_npys:05d}\t'+path)
                logger.write('\n')
        logger.close()

        logger = open(f"util/data/mf_image_data_{self.mode}.txt", 'w')
        for id_name in self.mf_split:
            vtx_path = sorted(glob.glob(os.path.join(f'{self.mf_base_path}/generated_video_original/{self.mode}/cropped_video/', id_name,'*.mp4')))
            for path in vtx_path:
                path = path.replace('.mp4', '')
                len_path_npys = len(glob.glob(os.path.join(path,'*.png')))
                logger.write(f'{len_path_npys:05d}\t'+path)
                logger.write('\n')
        logger.close()

        logger = open(f"util/data/coma_vertex_data_{self.mode}.txt", 'w')
        for id_name in self.coma_split:
            vtx_path = sorted(glob.glob(f'{self.coma_base_path}/{self.mode}/{id_name}/vertices_npy/*.npy'))
            for path in vtx_path:
                path = path.replace('.npy', '')
                len_path_npys = len(glob.glob(os.path.join(path,'*.npy')))
                logger.write(f'{len_path_npys:05d}\t'+path)
                logger.write('\n')
        logger.close()
        
        logger = open(f"util/data/coma_image_data_{self.mode}.txt", 'w')
        for id_name in self.coma_split:
            vtx_path = sorted(glob.glob(f'{self.coma_base_path}/{self.mode}/{id_name}/cropped_video/*.mp4'))
            for path in vtx_path:
                path = path.replace('.mp4', '')
                len_path_npys = len(glob.glob(os.path.join(path,'*.png')))
                logger.write(f'{len_path_npys:05d}\t'+path)
                logger.write('\n')
        logger.close()
        
    def get_COMA(self, index):
        ## index for data
        line_num = index # from sampler # int

        n_frame, vid_path = self.coma_vid_all[line_num].split('\t') # str, str
        rand_frame = torch.randint(self.cfg.train.window_size - 1, int(n_frame), (1,)).item()

        # current frame image
        image_path = os.path.join(vid_path, f'frame_{rand_frame+1:05d}.png')
        image = cv2.imread(image_path) # (H:512, W:512, 3)
        image = cv2.resize(image, (224,224)) # (224, 224, 3)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = torch.tensor(image).permute(2,0,1).float()/255.0 # [1, 3, 224, 224]

        # load expression vertices
        m_frame, anim_path = self.coma_anim_all[line_num].split('\t') # str, str

        # past frame images & vertices list
        past_imgs = []
        past_verts = []
        for f in range(rand_frame - (self.cfg.train.window_size - 1), rand_frame):
            # images
            img_path = os.path.join(vid_path,f'frame_{f+1:05d}.png')
            img = cv2.imread(img_path)
            img = cv2.resize(img, (224,224))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = torch.tensor(img).permute(2, 0, 1).float() / 255.0
            past_imgs.append(img)

            # vertices
            v_path = os.path.join(anim_path, f'{f:03d}.npy')
            v = np.load(v_path)
            v = v[self.flame_std['v_idx'],:3]
            past_verts.append(torch.tensor(v).float())

        past_images = torch.stack(past_imgs) # [F, 3, 224, 224]
        past_vertices = torch.stack(past_verts) # [F, V, 3]

        vertex_path = os.path.join(anim_path, f'{rand_frame:03d}.npy')
        id_name = vertex_path.split(self.mode+'/')[-1].split('/')[0]
        vertices = np.load(vertex_path) # expression vertices # (5023 3)

        # load template
        tmp = trimesh.load(os.path.join(self.coma_mesh_path, id_name+'.obj'), process=False, maintain_order=True)

        # apply transform for alignment
        vertices = vertices[self.flame_std['v_idx'],:3]
        template = tmp.vertices
        template = template[:,:3]
        dfn_info = os.path.join(self.coma_mesh_path, id_name+'_dfn_info.pt')

        return (
            image.float(),                       # frame image (resized)
            torch.tensor(template).float(),      # neutral face vertices
            torch.tensor(vertices).float(),      # expression face vertices, (n'th frame)
            torch.tensor(tmp.faces).long(),      # triangle indices (face indices),
            dfn_info, 
            self.flame_seg, # (3525, 20)
            past_images.float(),                 # past frame images
            past_vertices.float(),               # past frame expression vertices
        )
        
    def get_MF(self, index):

        ## index for data
        line_num = index # from sampler # int

        n_frame, vid_path = self.mf_vid_all[line_num].split('\t') # str, str
        rand_frame = torch.randint(self.cfg.train.window_size - 1, int(n_frame), (1,)).item()

        # current frame image
        image_path = os.path.join(vid_path,f'frame_{rand_frame+1:05d}.png')
        if not os.path.isfile(image_path):
            print(image_path)
        image = cv2.imread(image_path) # (H:512, W:512, 3)
        image = cv2.resize(image, (224,224)) # (224, 224, 3)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) 
        image = torch.tensor(image).permute(2,0,1).float()/255.0 # [1, 3, 224, 224]

        # load expression vertices
        m_frame, anim_path = self.mf_anim_all[line_num].split('\t') # str, str
        vertex_path = os.path.join(anim_path, f'{rand_frame:03d}.npy')
        id_name = vertex_path.split('vertices_npy/')[-1].split('/')[0]
        vertices = np.load(vertex_path) # expression vertices

        # past frame images & vertices list
        past_imgs = []
        past_verts = []
        for f in range(rand_frame - (self.cfg.train.window_size - 1), rand_frame):
            # images
            img_path = os.path.join(vid_path,f'frame_{f+1:05d}.png')
            img = cv2.imread(img_path)
            img = cv2.resize(img, (224,224))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = torch.tensor(img).permute(2, 0, 1).float() / 255.0
            past_imgs.append(img)

            # vertices
            v_path = os.path.join(anim_path, f'{f:03d}.npy')
            v = np.load(v_path)
            v = np.concatenate((v,np.ones((v.shape[0],1))),axis=-1) @ self.mf_mat.T
            past_verts.append(torch.tensor(v).float())
   
        past_images = torch.stack(past_imgs) # [F, 3, 224, 224]
        past_vertices = torch.stack(past_verts) # [F, V, 3]

        # load template
        tmp = trimesh.load(os.path.join(self.mf_mesh_path, id_name+'_mesh.obj'), process=False, maintain_order=True)

        # apply transform for alignment
        vertices = np.concatenate((vertices,np.ones((vertices.shape[0],1))),axis=-1) @ self.mf_mat.T
        template = tmp.vertices
        
        # DiffusionNet feature
        dfn_info = os.path.join(self.mf_mesh_path, id_name+'_mesh_dfn_info.pt')

        return (
            image.float(),                       # frame image (resized)
            torch.tensor(template).float(),      # neutral face vertices
            torch.tensor(vertices).float(),      # expression face vertices (n'th frame)
            torch.tensor(tmp.faces).long(),      # triangle indices (face indices),
            dfn_info, 
            self.mf_seg,
            past_images.float(),                 # past frame images
            past_vertices.float(),               # past frame expression vertices
        )
    
    def __getitem__(self, index):
        if index < len(self.coma_vid_all):
            return self.get_COMA(index)
        else:
            index = index-len(self.coma_vid_all)
            return self.get_MF(index)

class DataSampler(data.Sampler):
    def __init__(self, len_list, batch_size, iteration=1, shuffle=False, reverse=False):
        self.len_list = len_list
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.iteration = iteration
        self.reverse = reverse
        self.indices = self._get_indices()
        self.total = self.indices.shape[0]
        
    def _get_indices(self):
        """
        Returns:
            indices (np.ndarray): indices array for the data [N, Batch]
            labels (np.ndarray): labels for the data, just for debugging
        """
        indices = np.array([], dtype=int)
        
        start = 0        
        for idx, length in enumerate(self.len_list):
            _indices = np.arange(start, start+length, dtype=int) 
            start = _indices.shape[0]
            #rp = 8 if idx == 0 else 1 # truncated version
            rp = 1 # all dataset version
            _indices = np.tile(_indices, self.batch_size*self.iteration*rp)
            indices = np.r_[indices, _indices]
            
        indices = indices.reshape(-1, self.batch_size)
        return indices
        
    def __len__(self):
        return self.total
        
    def __iter__(self):
        idx = np.arange(self.indices.shape[0])
            
        if self.shuffle:
            idx = np.random.permutation(idx)
            indices = self.indices[idx]
        else:
            indices = self.indices
            
        if self.reverse:
            indices = self.indices[::-1]
            labels = self.labels[::-1]
        
        batch = indices.tolist()
        self.total = len(batch)
        
        return iter(batch)
        
class DataBatch:
    def __init__(self, data):
        """
        Returns
        -------
            data:
                img (3,224,224): # expression frame (resized)
                template (V,3): # neutral face vertices
                vertices (V,3): # expression face vertices
                faces (T, 3): # triangle indices (face indices),
                path_to_dfn_info (str): # for DiffusionNet
                segment (V, 20): segment label (obtained using NFS)
        """
        if data is not None: # essential !
            transposed_data = list(zip(*data))
        
            self.img = torch.stack(transposed_data[0], 0)
            self.template = torch.stack(transposed_data[1], 0)
            self.vertices = torch.stack(transposed_data[2], 0)
            self.faces = transposed_data[3][0]
            self.dfn_info = transposed_data[4]            
            self.segment = transposed_data[5][0]
            self.past_images = torch.stack(transposed_data[6], dim=0)
            self.past_vertices = torch.stack(transposed_data[7], dim=0)

            if len(transposed_data) > 8:
                self.pose_params = torch.stack(transposed_data[8],0)
                self.shape_params = torch.stack(transposed_data[9],0)
                self.expression_params = torch.stack(transposed_data[10],0)
                self.eyelid_params = torch.stack(transposed_data[11],0)
                self.jaw_params = torch.stack(transposed_data[12],0)
            
    def set_batch_dfn_info(self, dfn_info):
        # DiffusionNet precomputes
        self.mass = torch.stack(dfn_info[0], 0)
        self.L = torch.stack(dfn_info[1], 0)
        self.evals = torch.stack(dfn_info[2], 0)
        self.evecs = torch.stack(dfn_info[3], 0)
        self.grad_X = torch.stack(dfn_info[4], 0)
        self.grad_Y = torch.stack(dfn_info[5], 0)
        
    def to(self, device='cpu'):
        for id_ in self.__dict__.keys():
            attr = self.__getattribute__(id_)
            if isinstance(attr, torch.Tensor):
                self.__setattr__(id_, attr.to(device))
        return self
        
def collate_wrapper(batch, device="cpu"):
    return DataBatch(batch)#.to(device)

def load_dataloaders(cfg, flame_model, flame_std):
    train_dataset = Stage1_Dataset(cfg, is_train=True)
    train_sampler = DataSampler(
            [train_dataset.len_coma, train_dataset.len_mf], 
            cfg.train.batch_size, iteration=1,
            shuffle=True,
        )
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        collate_fn=partial(collate_wrapper, device=cfg.device),
        num_workers=cfg.train.num_workers,
    )

    valid_dataset = Stage1_Dataset(cfg, is_train=False)
    valid_sampler = DataSampler(
            [valid_dataset.len_coma, valid_dataset.len_mf], 
            cfg.train.batch_size, iteration=1,
            shuffle=True,
        )
    valid_loader = torch.utils.data.DataLoader(
        valid_dataset,
        batch_sampler=valid_sampler,
        collate_fn=partial(collate_wrapper, device=cfg.device),
        num_workers=cfg.train.num_workers,
    )
    print('-'*20)
    print(f'train data: {len(train_dataset)}')
    print(f'valid data: {len(valid_dataset)}')
    print('-'*20)
    return train_loader, valid_loader


@staticmethod
def set_seed(num):
    random.seed(num)
    torch.manual_seed(num)
    torch.cuda.manual_seed(num)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(num)
    

def sample_flame():
    import os
    import trimesh

    from smirk.src.FLAME.FLAME import FLAME
    from NFS.utils.matplotlib_rnd import plot_image_array

    mesh_std=np.load('NFS/utils/voca/standardization.npy',allow_pickle=True).item()
    
    set_seed(42)
    BASEPATH='./smirk/assets'
    SAVEPATH='/data/sihun/Anymate_data/flame_dummy'
    IMGSAVEPATH='/data/sihun/Anymate_data/flame_dummy_img'

    os.makedirs(SAVEPATH, exist_ok=True)
    os.makedirs(IMGSAVEPATH, exist_ok=True)
    
    flame_model=FLAME(base_path=BASEPATH,n_exp=50,n_shape=300)

    
    N = 128
    rand_shape_params = torch.randn(N, 300) # FLAME project page shows sampling range of +-2 
    torch.save(rand_shape_params, f"{SAVEPATH}/../rand_shape_params_N-{N}.pth")
    
    flame_input = {
        'pose_params': torch.zeros(N,3),
        'shape_params': rand_shape_params,
        'expression_params': torch.zeros(N,50),
        'eyelid_params': torch.zeros(N,2),
        'jaw_params': torch.zeros(N,3), 
    }
    
    flame_output = flame_model.forward(flame_input)

    batch_vertices = flame_output['vertices']
    for idx, vertices in tqdm(enumerate(batch_vertices)):
        # tmp = trimesh.Trimesh(vertices=vertices, faces=flame_model.faces_tensor, maintain_order=True,process=False)
        tmp = trimesh.Trimesh(vertices=vertices[mesh_std['v_idx']], faces=mesh_std['new_f'], maintain_order=True, process=False)
        _ = tmp.export(f"{SAVEPATH}/sampled-{idx:05d}.obj")
        #plot_image_array([vertices*6],[flame_model.faces_tensor], logdir=IMGSAVEPATH, name=f"sampled-{idx:05d}",save=True)
        plot_image_array([tmp.vertices*6],[tmp.faces], logdir=IMGSAVEPATH, name=f"sampled-{idx:05d}",save=True)

def modify_device_dfn_info():
    for num in range(128):
        dfn_info_path=f"/data/sihun/Anymate_data/flame_dummy_precomputes/sampled-{num:05d}_dfn_info.pkl"
        dfn_info=pickle.load(open(dfn_info_path, 'rb'))
        dfn_info = [_.to('cpu').float() if type(_) is not torch.Size else _  for _ in dfn_info]
        with open(dfn_info_path, 'wb') as f:
            pickle.dump(dfn_info,f)
            
def mean_obj():
    mesh_list = glob.glob('/data/serin/Multiface/mesh/original/*.obj')
    N = len(mesh_list)
    vertices=0
    faces=0
    for mesh_path in mesh_list:
        tmp = trimesh.load(mesh_path, process=False, maintain_order=True)
        vertices=vertices+tmp.vertices
        faces=faces+tmp.faces
    vertices=vertices/N
    faces=faces/N
    mean_mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    _=mean_mesh.export('mean_mesh.obj')
    
if __name__ == "__main__":
    """
    python dataloader.py
    """
    from NFS.utils.matplotlib_rnd import plot_image_array    
    dataset = Stage1_Dataset(is_train=False)
    
    dataloader = torch.utils.data.DataLoader(
        dataset,
        shuffle=True,
        collate_fn=partial(collate_wrapper, device='cuda'),
        num_workers=0,
    )
    
    pbar = tqdm(enumerate(dataloader), total=dataset.data_len)
    for idx, batch in pbar:
        img = batch["img"]
        pbar.set_description(f"{idx}-{img.shape}")
        