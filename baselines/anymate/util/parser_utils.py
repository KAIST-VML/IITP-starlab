import argparse
from omegaconf import OmegaConf

def parse_yaml(args):
    # load yaml
    cfg = OmegaConf.load(args.config)
    
    # set struct
    OmegaConf.set_struct(cfg, True)
    
    # update with argparse
    cfg.update(vars(args))
    
    # make as Namespace
    cfg = argparse.Namespace(**cfg)
    
    return cfg

def Options():
    parser = argparse.ArgumentParser(description='NFS train')
    parser.add_argument('-c', '--config', default='config/train.yaml', help='config file path')
    parser.add_argument("--device",       type=str,   default="cuda")
    # parser.add_argument("--fps",          type=int,   default=30) # not used

    args = parser.parse_args()
    return args
    
def TestOptions():
    parser = argparse.ArgumentParser(description='NFS test')
    parser.add_argument('-c','--config', type=str, default='config/test.yaml', help='config file path')
    parser.add_argument('-i,','--image', type=str, default='_tmp/cropped_image_expression.png')
    parser.add_argument('-v','--video', type=str, default='_tmp/mouth_open.mp4', help='Path to input video file (.mp4)')
    parser.add_argument('-m,','--mesh', type=str, default='/data/sihun/Anymate_data/flame_dummy/sampled-00000.obj')
    parser.add_argument('-o,','--out_dir', type=str, default='output')
    parser.add_argument('--device', type=str, default='cuda')
    # parser.add_argument("--fps",          type=int,   default=30) # not used
    
    args = parser.parse_args()
    return args