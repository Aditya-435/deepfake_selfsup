# models/vit_selfsup.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import math

from config import IMG_SIZE, PATCH_SIZE, EMBED_DIM, NUM_PATCHES

# --- Patch + ViT encoder ---

class PatchEmbed(nn.Module):
    def __init__(self, img_size=IMG_SIZE, patch_size=PATCH_SIZE, in_chans=3, embed_dim=EMBED_DIM):
        super().__init__()
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # x: B, C, H, W
        x = self.proj(x)         # B, D, H', W'
        x = rearrange(x, 'b d h w -> b (h w) d')
        return x                 # B, N, D


class ViTEncoder(nn.Module):
    def __init__(self, embed_dim=EMBED_DIM, depth=6, heads=8, mlp_dim=512, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleDict({
                'norm1': nn.LayerNorm(embed_dim),
                'attn': nn.MultiheadAttention(embed_dim, heads, dropout=dropout, batch_first=True),
                'norm2': nn.LayerNorm(embed_dim),
                'mlp': nn.Sequential(
                    nn.Linear(embed_dim, mlp_dim),
                    nn.GELU(),
                    nn.Linear(mlp_dim, embed_dim),
                )
            }))

    def forward(self, x):
        for blk in self.layers:
            x_norm = blk['norm1'](x)
            attn_out, _ = blk['attn'](x_norm, x_norm, x_norm)
            x = x + attn_out
            x = x + blk['mlp'](blk['norm2'](x))
        return x


class VisionTransformer(nn.Module):
    def __init__(self, img_size=IMG_SIZE, patch_size=PATCH_SIZE, embed_dim=EMBED_DIM,
                 depth=6, heads=8, mlp_dim=512):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, 3, embed_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, 1 + NUM_PATCHES, embed_dim))
        self.encoder = ViTEncoder(embed_dim, depth, heads, mlp_dim)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        # x: B, 3, H, W
        B = x.shape[0]
        x = self.patch_embed(x)          # B, N, D
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)   # B, 1+N, D
        x = x + self.pos_embed[:, :x.size(1), :]
        x = self.encoder(x)
        x = self.norm(x)
        return x                         # B, 1+N, D

# --- Student–teacher wrapper for self-supervision ---

class ProjectionHead(nn.Module):
    def __init__(self, dim_in=EMBED_DIM, dim_hidden=512, dim_out=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim_in, dim_hidden),
            nn.GELU(),
            nn.Linear(dim_hidden, dim_hidden),
            nn.GELU(),
            nn.Linear(dim_hidden, dim_out),
        )

    def forward(self, x):
        return self.mlp(x)


class SelfSupStudentTeacher(nn.Module):
    """
    Simplified implementation of the paper's idea:
    - ViT backbone
    - Student & Teacher networks (EMA)
    - Projection head shared for CLS and patch tokens
    - Loss = CLS contrastive (cross-view) + masked patch prediction loss
    """
    def __init__(self, img_size=IMG_SIZE, patch_size=PATCH_SIZE, embed_dim=EMBED_DIM):
        super().__init__()
        self.student_backbone = VisionTransformer(img_size, patch_size, embed_dim)
        self.teacher_backbone = VisionTransformer(img_size, patch_size, embed_dim)
        # initialize teacher as student
        self.teacher_backbone.load_state_dict(self.student_backbone.state_dict())

        self.student_proj = ProjectionHead(embed_dim)
        self.teacher_proj = ProjectionHead(embed_dim)
        self.teacher_proj.load_state_dict(self.student_proj.state_dict())

        self.momentum = 0.996

    @torch.no_grad()
    def _update_teacher(self):
        # EMA update
        for t_param, s_param in zip(self.teacher_backbone.parameters(), self.student_backbone.parameters()):
            t_param.data.mul_(self.momentum).add_((1 - self.momentum) * s_param.data)
        for t_param, s_param in zip(self.teacher_proj.parameters(), self.student_proj.parameters()):
            t_param.data.mul_(self.momentum).add_((1 - self.momentum) * s_param.data)

    def _mask_patches(self, x, mask_ratio=0.5):
        """
        x: B, 1+N, D (tokens)
        We mask a subset of patch tokens (not the CLS). Returns masked tokens and boolean mask.
        """
        B, T, D = x.shape
        N = T - 1
        num_mask = int(mask_ratio * N)
        device = x.device

        # indices 1..T-1 are patch tokens
        patch_indices = torch.arange(1, T, device=device)
        # same masking pattern per batch item (for simplicity)
        perm = torch.randperm(N, device=device)
        mask_idx = patch_indices[perm[:num_mask]]
        mask = torch.zeros(T, dtype=torch.bool, device=device)
        mask[mask_idx] = True
        mask = mask.unsqueeze(0).repeat(B, 1)   # B, T

        x_masked = x.clone()
        # replace masked patch tokens with zero (could learn mask token)
        x_masked[mask] = 0.0
        return x_masked, mask

    def forward(self, view1, view2, mask_ratio=0.5):
        """
        view1, view2: two augmented views of same images, shape Bx3xHxW
        Returns loss, and optionally some debug tensors.
        """
        # forward student
        s_tokens_u = self.student_backbone(view1)   # B, 1+N, D
        s_tokens_v = self.student_backbone(view2)

        # masked copies for patch loss
        s_tokens_u_masked, mask_u = self._mask_patches(s_tokens_u, mask_ratio)
        s_tokens_v_masked, mask_v = self._mask_patches(s_tokens_v, mask_ratio)

        # teacher (no grad, EMA)
        with torch.no_grad():
            t_tokens_u = self.teacher_backbone(view1)
            t_tokens_v = self.teacher_backbone(view2)

        # Projection for CLS
        s_cls_u = self.student_proj(s_tokens_u[:, 0, :])
        s_cls_v = self.student_proj(s_tokens_v[:, 0, :])
        t_cls_u = self.teacher_proj(t_tokens_u[:, 0, :])
        t_cls_v = self.teacher_proj(t_tokens_v[:, 0, :])

        # CLS loss (symmetric)
        # normalize and compute MSE (could use cross-entropy on logits as in paper)
        def _norm(x): return F.normalize(x, dim=-1)
        loss_cls = 0.5 * F.mse_loss(_norm(s_cls_u), _norm(t_cls_v)) + \
                   0.5 * F.mse_loss(_norm(s_cls_v), _norm(t_cls_u))

        # Patch-wise prediction loss: student masked tokens try to match teacher full tokens on masked positions
        # Get patch tokens only (exclude CLS)
        s_patch_u = self.student_proj(s_tokens_u_masked[:, 1:, :])   # B,N,Dp
        s_patch_v = self.student_proj(s_tokens_v_masked[:, 1:, :])
        t_patch_u = self.teacher_proj(t_tokens_u[:, 1:, :])
        t_patch_v = self.teacher_proj(t_tokens_v[:, 1:, :])

        # boolean mask for patches (remove CLS)
        mask_u_p = mask_u[:, 1:]   # B,N
        mask_v_p = mask_v[:, 1:]

        # L2 on masked positions
        def masked_l2(pred, target, m):
            if m.sum() == 0:
                return torch.tensor(0.0, device=pred.device)
            diff = pred[m] - target[m]
            return (diff ** 2).mean()

        loss_mim = 0.5 * masked_l2(s_patch_u, t_patch_u, mask_u_p) + \
                   0.5 * masked_l2(s_patch_v, t_patch_v, mask_v_p)

        loss = loss_cls + loss_mim

        # update teacher
        with torch.no_grad():
            self._update_teacher()

        return loss

    @torch.no_grad()
    def extract_patches(self, x):
        """
        Use teacher backbone to get patch embeddings: returns B, N, D (no CLS).
        """
        tokens = self.teacher_backbone(x)  # B, 1+N, D
        return tokens[:, 1:, :]
