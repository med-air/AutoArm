import cv2
import numpy as np
from scipy.ndimage.morphology import distance_transform_edt as distrans


def _dice(gt, noise):
    """
    Calculate dice score for true mask and noise mask, for evaluating noise level.
    """
    eps = 1e-5
    inter = (gt * noise).sum().astype(np.float32)
    return 2 * inter / (gt.sum() + noise.sum() + eps).astype(np.float32)


def add_seg_MarkovNoise_random(gt, T, theta1, theta2, theta3):
    """
    Generate Markov segmentation noise (2D version).
    """
    noise = gt.copy()
    ps = np.random.rand(T)
    for t in range(T):
        if ps[t] < theta1:
            edge = (distrans(1 - noise) == 1).nonzero()
            edge = list(zip(edge[0], edge[1]))
            prob = np.random.rand(len(edge))
            for i in range(len(edge)):
                e = edge[i]
                if prob[i] < theta2:
                    noise[e[0], e[1]] = 1 - noise[e[0], e[1]]
        else:
            edge = (distrans(noise) == 1).nonzero()
            edge = list(zip(edge[0], edge[1]))
            prob = np.random.rand(len(edge))
            for i in range(len(edge)):
                e = edge[i]
                if prob[i] < theta2:
                    noise[e[0], e[1]] = 1 - noise[e[0], e[1]]
    mask = np.random.rand(noise.shape[0], noise.shape[1])
    noise = np.where(mask > theta3, noise, 1 - noise)
    noise = (noise * 255).astype(np.uint8)
    noise = cv2.GaussianBlur(noise, (5, 5), 2, 2)
    noise = np.array(noise / 255 > 0.5)
    print("Dice {:.2f}".format(_dice(gt, noise)))
    return noise.astype(int)
