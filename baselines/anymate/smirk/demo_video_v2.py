import torch
import cv2
import numpy as np
import argparse
import os
import subprocess
import pickle
from skimage.transform import estimate_transform, warp
from src.smirk_encoder import SmirkEncoder
from src.FLAME.FLAME import FLAME
from src.renderer.renderer import Renderer
from utils.mediapipe_utils import run_mediapipe
from datasets.base_dataset import create_mask
import torch.nn.functional as F
from pytorch3d.io import load_obj
from pytorch3d.structures import Meshes
from pytorch3d.renderer import OrthographicCameras, RasterizationSettings, MeshRenderer, MeshRasterizer, SoftGouraudShader, PointLights, TexturesVertex, BlendParams, Materials


def render_video(mesh_vertex_sets, faces, out_path, image_size=512, device='cuda'):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    temp_dir = "temp_frames"
    os.makedirs(temp_dir, exist_ok=True)

    F = mesh_vertex_sets[0].shape[0]
    faces = faces.squeeze(0).long().to(device)

    cam_T = torch.tensor([[0.0, 0.0, 0.5]], device=device)
    cameras = OrthographicCameras(device=device, T=cam_T)
    lights = PointLights(device=device, location=[[0., 0., -1.]])  
    raster_settings = RasterizationSettings(image_size=image_size, blur_radius=0.0, faces_per_pixel=1)
    blend_params = BlendParams(background_color=(0.0, 0.0, 0.0))
    materials = Materials(
        device=device,
        ambient_color=[[1.0, 1.0, 1.0]],
        diffuse_color=[[1.0, 1.0, 1.0]],
        specular_color=[[0.0, 0.0, 0.0]],
        shininess=1.0
    )

    renderer = MeshRenderer(
        rasterizer=MeshRasterizer(cameras=cameras, raster_settings=raster_settings),
        shader=SoftGouraudShader(device=device, cameras=cameras, lights=lights, materials=materials, blend_params=blend_params)
    )

    R = torch.tensor([[-1,0,0],[0,1,0],[0,0,-1]], dtype=torch.float32, device=device)
    vertex_colors = torch.ones_like(mesh_vertex_sets[0]).to(device)

    for f in range(F):
        imgs = []
        for verts_all in mesh_vertex_sets:
            verts = verts_all[f].to(device) * 5.0
            verts = verts @ R.T
            textures = TexturesVertex(verts_features=vertex_colors[f].unsqueeze(0))
            mesh = Meshes(verts=[verts], faces=[faces], textures=textures)
            rendered = renderer(mesh)[0, ..., :3].detach().cpu().numpy()
            img = (rendered * 255).astype(np.uint8)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            imgs.append(img)

        full_image = np.hstack(imgs)
        cv2.imwrite(f"{temp_dir}/frame_{f:04d}.png", full_image)

    cmd = (
        f'ffmpeg -y -framerate 30 '
        f'-i {temp_dir}/frame_%04d.png '
        f'-c:v libx264 -crf 23 -pix_fmt yuv420p {out_path}'
    )
    subprocess.run(cmd, shell=True)

    for f in range(F):
        os.remove(f"{temp_dir}/frame_{f:04d}.png")
    os.rmdir(temp_dir)


def crop_face(frame, landmarks, scale=1.0, image_size=224):
    left = np.min(landmarks[:, 0])
    right = np.max(landmarks[:, 0])
    top = np.min(landmarks[:, 1])
    bottom = np.max(landmarks[:, 1])

    h, w, _ = frame.shape
    old_size = (right - left + bottom - top) / 2
    center = np.array([right - (right - left) / 2.0, bottom - (bottom - top) / 2.0])

    size = int(old_size * scale)

    # crop image
    src_pts = np.array([[center[0] - size / 2, center[1] - size / 2], [center[0] - size / 2, center[1] + size / 2],
                        [center[0] + size / 2, center[1] - size / 2]])
    DST_PTS = np.array([[0, 0], [0, image_size - 1], [image_size - 1, 0]])
    tform = estimate_transform('similarity', src_pts, DST_PTS)

    return tform


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=str, default='cuda', help='Device to run the model on')
    parser.add_argument('--checkpoint', type=str, default='pretrained_models/SMIRK_em1.pt', help='Path to the checkpoint')
    parser.add_argument('--crop', type=bool, default=True, help='Crop the face using mediapipe')
    parser.add_argument('--render_orig', type=bool, default=True, help='Present the result w.r.t. the original image/video size')
    parser.add_argument('--input_path', type=str, default='samples/mead_90.png', help='Path to the input image/video')
    parser.add_argument('--out_path', type=str, default='output', help='Path to save the output (will be created if not exists)')
    args = parser.parse_args()

    input_image_size = 224
    
    smirk_encoder = SmirkEncoder().to(args.device)
    checkpoint = torch.load(args.checkpoint)
    checkpoint_encoder = {k.replace('smirk_encoder.', ''): v for k, v in checkpoint.items() if 'smirk_encoder' in k} # checkpoint includes both smirk_encoder and smirk_generator
    smirk_encoder.load_state_dict(checkpoint_encoder)
    smirk_encoder.eval()

    flame = FLAME().to(args.device)
    renderer = Renderer().to(args.device)
    cap = cv2.VideoCapture(args.input_path)

    if not cap.isOpened():
        print('Error opening video file')
        exit()

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # calculate size of output video
    out_width = video_width
    out_height = video_height
    out_width *= 2

    if not os.path.exists(args.out_path):
        os.makedirs(args.out_path)

    posed_vertices_all = []
    frontal_vertices_all = []
    neutral_vertices_all = []
    pose_params_all = []

    cap_out = cv2.VideoWriter(f"{args.out_path}/{args.input_path.split('/')[-1].split('.')[0]}.mp4", cv2.VideoWriter_fourcc(*'mp4v'), video_fps, (out_width, out_height))
    print(f"Video will be saved at {args.out_path}/{args.input_path.split('/')[-1].split('.')[0]}.mp4")

    while True:
        ret, image = cap.read()
        if not ret:
            break
        with torch.no_grad():
            kpt_mediapipe = run_mediapipe(image)

            # crop face
            if (kpt_mediapipe is None):
                print('Could not find landmarks for the image using mediapipe and cannot crop the face. Exiting...')
                exit()
            kpt_mediapipe = kpt_mediapipe[..., :2]
            tform = crop_face(image,kpt_mediapipe,scale=1.4,image_size=input_image_size)            
            cropped_image = warp(image, tform.inverse, output_shape=(224, 224), preserve_range=True).astype(np.uint8)
            cropped_kpt_mediapipe = np.dot(tform.params, np.hstack([kpt_mediapipe, np.ones([kpt_mediapipe.shape[0],1])]).T).T
            cropped_kpt_mediapipe = cropped_kpt_mediapipe[:,:2]
            cropped_image = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2RGB)
            cropped_image = cv2.resize(cropped_image, (224,224))
            cropped_image = torch.tensor(cropped_image).permute(2,0,1).unsqueeze(0).float()/255.0
            cropped_image = cropped_image.to(args.device)

            outputs = smirk_encoder(cropped_image)
            #import pdb;pdb.set_trace()
            flame_output = flame.forward(outputs)
            
            # Anymate -----------------------------------------------------------------------------------
            posed_vertices_all.append(flame_output['vertices'].detach().cpu())           # [1, 5023, 3]
            #frontal_vertices_all.append(flame_output['frontal_vertices'].detach().cpu()) # [1, 5023, 3]
            #neutral_vertices_all.append(flame_output['no_exp_vertices'].detach().cpu())  # [1, 5023, 3]
            #pose_params_all.append(flame_output['pose_params'].detach().cpu())           # [3,]
            # -------------------------------------------------------------------------------------------

            renderer_output = renderer.forward(flame_output['vertices'], outputs['cam'],
                                                landmarks_fan=flame_output['landmarks_fan'], landmarks_mp=flame_output['landmarks_mp'])
            
            rendered_img = renderer_output['rendered_img']
            rendered_img_numpy = (rendered_img.squeeze(0).permute(1,2,0).detach().cpu().numpy()*255.0).astype(np.uint8)               
            rendered_img_orig = warp(rendered_img_numpy, tform, output_shape=(video_height, video_width), preserve_range=True).astype(np.uint8)
            rendered_img_orig = torch.Tensor(rendered_img_orig).permute(2,0,1).unsqueeze(0).float()/255.0
            full_image = torch.Tensor(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).permute(2,0,1).unsqueeze(0).float()/255.0
            grid = torch.cat([full_image, rendered_img_orig], dim=3)
            grid_numpy = grid.squeeze(0).permute(1,2,0).detach().cpu().numpy()*255.0
            grid_numpy = grid_numpy.astype(np.uint8)
            grid_numpy = cv2.cvtColor(grid_numpy, cv2.COLOR_BGR2RGB)
            cap_out.write(grid_numpy)
            torch.cuda.empty_cache()

    cap.release()
    cap_out.release()

    # Anymate -------------------------------------------------------------
    posed_vertices = torch.cat(posed_vertices_all)         # [F, 5023, 3]
    #frontal_vertices = torch.cat(frontal_vertices_all)     # [F, 5023, 3]
    #neutral_vertices = torch.cat(neutral_vertices_all)     # [F, 5023, 3]
    #pose_params = torch.cat(pose_params_all)               # [F, 3]
    #offset_vertices = frontal_vertices - neutral_vertices[0]  # [F, 5023, 3]

    _, faces, _ = load_obj('assets/head_template.obj')
    faces = faces.verts_idx[None, ...]

    #render_video([posed_vertices, frontal_vertices, neutral_vertices], faces, out_path='./check.mp4')
    render_video([posed_vertices], faces, out_path='./check.mp4')


    #torch.save(offset_vertices, os.path.join(folder, 'offset.pt'))
    #torch.save(pose_params, os.path.join(folder, 'pose_params.pt'))
    #torch.save(posed_vertices, os.path.join(folder, 'source_posed_vertices.pt'))
    #torch.save(frontal_vertices, os.path.join(folder, 'source_frontal_vertices.pt'))
    #torch.save(neutral_vertices, os.path.join(folder, 'source_neutral_vertices.pt'))

    # ---------------------------------------------------------------------

# [Usage]
# python demo_video_v2.py --input_path samples/dafoe.mp4