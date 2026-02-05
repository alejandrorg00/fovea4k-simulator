import numpy as np
import cv2


import numpy as np
import cv2


# =============================================================================
# FOVEATION: CROP
# =============================================================================
def foveate_crop(frame, cx, cy, crop_w, crop_h, pad_value=0):
    """ Center crop with padding """
    frame = np.asarray(frame)
    if frame.ndim not in (2, 3):
        raise ValueError(f"foveate_crop expects (H,W) or (H,W,C). Got {frame.shape}")

    H, W = frame.shape[:2]
    half_w = crop_w // 2
    half_h = crop_h // 2

    x0, x1 = cx - half_w, cx - half_w + crop_w
    y0, y1 = cy - half_h, cy - half_h + crop_h

    # Allocate output
    if frame.ndim == 2:
        out = np.full((crop_h, crop_w), pad_value, dtype=np.uint8)
    else:
        C = frame.shape[2]
        out = np.zeros((crop_h, crop_w, C), dtype=np.uint8)
        out[...] = np.array(pad_value, dtype=np.uint8)

    # Source bounds
    src_x0 = max(0, x0)
    src_x1 = min(W, x1)
    src_y0 = max(0, y0)
    src_y1 = min(H, y1)

    # Destination bounds
    dst_x0 = src_x0 - x0
    dst_x1 = dst_x0 + (src_x1 - src_x0)
    dst_y0 = src_y0 - y0
    dst_y1 = dst_y0 + (src_y1 - src_y0)

    if (src_x1 > src_x0) and (src_y1 > src_y0):
        out[dst_y0:dst_y1, dst_x0:dst_x1, ...] = frame[src_y0:src_y1, src_x0:src_x1, ...]

    return out


# =============================================================================
# FOVEATION: BLACK (GAUSSIAN MASK)
# =============================================================================
def foveate_black(frame, peak_x, peak_y, sigma, eps=1e-8):
    """ Gaussian multiplicative mask centered at (peak_x, peak_y) """
    frame = np.asarray(frame)
    if frame.ndim not in (2, 3):
        raise ValueError(f"foveate_black expects (H,W) or (H,W,C). Got {frame.shape}")

    H, W = frame.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    g = np.exp(
        -0.5 * (
            ((xx - peak_x) / (sigma + eps)) ** 2 +
            ((yy - peak_y) / (sigma + eps)) ** 2
        )
    ).astype(np.float32)

    g = (g - g.min()) / (g.max() - g.min() + eps)  # normalize to [0,1]

    if frame.ndim == 2:
        out = frame.astype(np.float32) * g
    else:
        out = frame.astype(np.float32) * g[:, :, None]

    return np.clip(out, 0, 255).astype(np.uint8)


# =============================================================================
# FOVEATION: BLUR (MULTI-SCALE)
# =============================================================================
def foveate_blur(frame, cx, cy, sigma0=1e-8, sigma_max=50.0, n_scales=6):
    """
    Multi-scale foveated blur.
    Sharp near (cx, cy), increasingly blurred in the periphery.

    """
    frame = np.asarray(frame)
    if frame.ndim not in (2, 3):
        raise ValueError(f"foveate_blur expects (H,W) or (H,W,C). Got {frame.shape}")

    H, W = frame.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    r_max = np.sqrt(W ** 2 + H ** 2)

    sigma_map = sigma0 + (sigma_max - sigma0) * (r / (r_max + 1e-8))

    sigmas = np.linspace(sigma0, sigma_max, n_scales).astype(np.float32)
    step = np.mean(np.diff(sigmas)) if n_scales > 1 else (sigma_max - sigma0)
    delta = max(1e-3, 0.5 * step)

    # Blur pyramid
    blurred = [cv2.GaussianBlur(frame, (0, 0), float(s)) for s in sigmas]
    blurred_stack = np.stack(blurred, axis=-1).astype(np.float32)
    # gray:  H,W,S
    # color: H,W,C,S

    diff = (sigma_map[..., None] - sigmas[None, None, :]) ** 2
    w = np.exp(-diff / (2.0 * delta ** 2 + 1e-8)).astype(np.float32)
    w /= np.sum(w, axis=-1, keepdims=True) + 1e-8

    if frame.ndim == 2:
        out = np.sum(w * blurred_stack, axis=-1)
    else:
        out = np.sum(blurred_stack * w[:, :, None, :], axis=-1)

    return np.clip(out, 0, 255).astype(np.uint8)


# =============================================================================
# Gaussian keep-probabilities (event-space)
# =============================================================================
def gaussian_2D(coordinate, percentage, resolution, theta=0.0):
    """ Build a 2D (optionally rotated) Gaussian mask over an image grid """
    x0, y0 = coordinate
    height, width = resolution

    sigma_Y, sigma_X = (percentage * np.asarray(resolution)).astype(np.float32)
    sigma_X = max(1.0, float(sigma_X))
    sigma_Y = max(1.0, float(sigma_Y))

    X, Y = np.meshgrid(np.arange(width, dtype=np.float32),
                       np.arange(height, dtype=np.float32))

    a = (np.cos(theta) ** 2) / (2 * sigma_X ** 2) + (np.sin(theta) ** 2) / (2 * sigma_Y ** 2)
    b = (-np.sin(2 * theta)) / (4 * sigma_X ** 2) + (np.sin(2 * theta)) / (4 * sigma_Y ** 2)
    c = (np.sin(theta) ** 2) / (2 * sigma_X ** 2) + (np.cos(theta) ** 2) / (2 * sigma_Y ** 2)

    g = np.exp(-(a * (X - x0) ** 2 + 2 * b * (X - x0) * (Y - y0) + c * (Y - y0) ** 2))
    return g


def foveate_events(window_tensor, peak_x, peak_y, percentage, resolution):
    """ Event-space foveation of an accumulated event window """
    win = window_tensor.detach().cpu().numpy().squeeze(0).astype(np.uint8)  # H x W
    H, W = win.shape
    ys, xs = np.nonzero(win > 0)
    if len(xs) == 0:
        return np.zeros((H, W), dtype=np.uint8)

    g = gaussian_2D((peak_x, peak_y), percentage, (H, W))  # H x W
    keep_probs = g[ys, xs].astype(np.float64)
    s = keep_probs.sum()
    if s <= 0:
        return np.zeros((H, W), dtype=np.uint8)

    keep_probs /= s
    num_events = len(xs)

    idx = np.random.choice(num_events, size=num_events, replace=True, p=keep_probs)
    idx = np.unique(idx)

    sel_x = xs[idx]
    sel_y = ys[idx]

    frame = np.histogram2d(sel_y, sel_x, [np.arange(H + 1), np.arange(W + 1)])[0]
    if frame.max() > 0:
        frame = (255.0 * frame / frame.max()).astype(np.uint8)
    else:
        frame = frame.astype(np.uint8)
    return frame
