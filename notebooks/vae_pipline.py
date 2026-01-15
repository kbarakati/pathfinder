import numpy as np
import torch
import random
import pyroved as pv

# ----------------------------
# Seeds (exactly as notebook)
# ----------------------------

def set_seed(seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

# ----------------------------
# Normalization
# ----------------------------

def norm2d(img: np.ndarray) -> np.ndarray:
    return (img - np.min(img)) / (np.max(img) - np.min(img))

def normalize_minmax(patches, eps=1e-8):
    patches = patches.astype(np.float32)
    axes = tuple(range(1, patches.ndim))
    p_min = patches.min(axis=axes, keepdims=True)
    p_max = patches.max(axis=axes, keepdims=True)
    return (patches - p_min) / (p_max - p_min + eps)

# ----------------------------
# Sliding window
# ----------------------------

def sliding_window(img, window_size, stride):

    ww, wh = window_size

    if isinstance(stride, int):
        sw = sh = stride
    else:
        sw, sh = stride

    H, W = img.shape[:2]

    patches = []
    centers = []

    for y in range(0, H - wh + 1, sh):
        for x in range(0, W - ww + 1, sw):
            patches.append(img[y:y + wh, x:x + ww])

            yc = y + wh / 2
            xc = x + ww / 2
            centers.append((yc, xc))

    return np.array(patches), np.array(centers)

# ----------------------------
# Data prep (EXACT logic)
# ----------------------------

def prepare_training_data(img, window_size, stride):

    img = norm2d(img)

    patches, centers = sliding_window(img, window_size, stride)
    patches_norm = normalize_minmax(patches)

    train_data = torch.tensor(patches_norm, dtype=torch.float32)
    train_data = train_data.unsqueeze(1)

    return train_data, centers

# ----------------------------
# Build VAE (EXACT)
# ----------------------------

def build_vae(in_dim,
              latent_dim=2,
              hidden_dim_e=[512,512],
              hidden_dim_d=[512,512],
              seed=0):

    set_seed(seed)

    vae = pv.models.iVAE(
        in_dim,
        latent_dim=latent_dim,
        hidden_dim_e=hidden_dim_e,
        hidden_dim_d=hidden_dim_d,
        invariances=None,
        seed=seed
    )

    return vae

# ----------------------------
# Train VAE (EXACT)
# ----------------------------

def train_vae(vae,
              train_data,
              batch_size=48,
              epochs=100,
              seed=0):

    loader = pv.utils.init_dataloader(train_data, batch_size=batch_size, seed=seed)

    trainer = pv.trainers.SVItrainer(vae)

    for e in range(epochs):
        trainer.step(loader)
        trainer.print_statistics()

    return vae

# ----------------------------
# Save / Load
# ----------------------------

def save_vae(vae, path):
    vae.save_weights(path)

def load_vae(path, in_dim, latent_dim, hidden_dim_e, hidden_dim_d, seed=0):

    vae = build_vae(in_dim, latent_dim, hidden_dim_e, hidden_dim_d, seed)
    vae.load_weights(path)
    return vae

# ----------------------------
# Latent extraction
# ----------------------------

def extract_latents(vae, data):
    z_mean, z_sd = vae.encode(data)
    return z_mean, z_sd

# ----------------------------
# Manifold
# ----------------------------

def latent_manifold(vae, d=10, draw_grid=True, origin="lower"):
    return vae.manifold2d(d=d, draw_grid=draw_grid, origin=origin)
