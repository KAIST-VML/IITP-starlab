import sys
import os
import cv2
import glob
import numpy as np
from skimage.transform import estimate_transform, warp

# mediapipe_utils 경로 추가
sys.path.append('/source/serin/Anymate/smirk/utils')
from mediapipe_utils import run_mediapipe

def crop_face(image, landmarks, scale=1.4, image_size=224):
    left = np.min(landmarks[:, 0])
    right = np.max(landmarks[:, 0])
    top = np.min(landmarks[:, 1])
    bottom = np.max(landmarks[:, 1])
    old_size = (right - left + bottom - top) / 2
    center = np.array([right - (right - left) / 2.0, bottom - (bottom - top) / 2.0])
    size = int(old_size * scale)

    src_pts = np.array([
        [center[0] - size / 2, center[1] - size / 2],
        [center[0] - size / 2, center[1] + size / 2],
        [center[0] + size / 2, center[1] - size / 2]
    ])
    dst_pts = np.array([
        [0, 0],
        [0, image_size - 1],
        [image_size - 1, 0]
    ])
    tform = estimate_transform('similarity', src_pts, dst_pts)
    cropped = warp(image, tform.inverse, output_shape=(image_size, image_size), preserve_range=True).astype(np.uint8)
    cropped = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)

    return cropped

def overwrite_all_images_in_folder(target_folder):
    image_paths = glob.glob(os.path.join(target_folder, "*.jpg")) + \
                  glob.glob(os.path.join(target_folder, "*.png"))

    for path in image_paths:
        image = cv2.imread(path)
        if image is None:
            print(f"Cannot read: {path}")
            continue

        kpt = run_mediapipe(image)
        if kpt is None:
            print(f"No face detected: {path}")
            continue

        kpt = kpt[..., :2]
        cropped = crop_face(image, kpt)

        cv2.imwrite(path, cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR))
        print(f"Overwritten: {path}")

overwrite_all_images_in_folder("/source/inyup/PG2023/deeplearning/anymate_dataset/COMA/FaceTalk_170809_00138_TA/test/char/mouth_up")