import time
import math
from functools import partial
from typing import Optional, Callable

from sympy import Nor
from models.MGA-Unet import blocks
from mamba_ssm import Mamba
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import rearrange, repeat
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref
except:
    pass

# an alternative for mamba_ssm (in which causal_conv1d is needed)
try:
    from selective_scan import selective_scan_fn as selective_scan_fn_v1
    from selective_scan import selective_scan_ref as selective_scan_ref_v1
except:
    pass

DropPath.__repr__ = lambda self: f"timm.DropPath({self.drop_prob})"
class LinearProjection(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, bias=True):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.to_q = nn.Linear(dim, inner_dim, bias=bias)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=bias)
        self.dim = dim
        self.inner_dim = inner_dim

    def forward(self, x, attn_kv=None):
        B_, N, C = x.shape
        if attn_kv is not None:
            attn_kv = attn_kv.unsqueeze(0).repeat(B_, 1, 1)
        else:
            attn_kv = x
        N_kv = attn_kv.size(1)
        q = self.to_q(x).reshape(B_, N, 1, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        kv = self.to_kv(attn_kv).reshape(B_, N_kv, 2, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        q = q[0]
        k, v = kv[0], kv[1]
        return q, k, v

class WindowAttention_sparse(nn.Module):
    def __init__(self, dim, win_size, num_heads=8, token_projection='linear', qkv_bias=True, qk_scale=None, attn_drop=0.,
                 proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.win_size = win_size  # Wh, Ww
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * win_size[0] - 1) * (2 * win_size[1] - 1), num_heads))

        coords_h = torch.arange(self.win_size[0])
        coords_w = torch.arange(self.win_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.win_size[0] - 1
        relative_coords[:, :, 1] += self.win_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.win_size[1] - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)
        trunc_normal_(self.relative_position_bias_table, std=.02)

        if token_projection == 'linear':
            self.qkv = LinearProjection(dim, num_heads, dim // num_heads, bias=qkv_bias)
        else:
            raise Exception("Projection error!")

        self.token_projection = token_projection
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.softmax = nn.Softmax(dim=-1)
        self.relu = nn.ReLU()
        self.w = nn.Parameter(torch.ones(2))

    def forward(self, x, attn_kv=None, mask=None):
        B_, N, C = x.shape
        q, k, v = self.qkv(x, attn_kv)
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.win_size[0] * self.win_size[1], self.win_size[0] * self.win_size[1], -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        ratio = attn.size(-1) // relative_position_bias.size(-1)
        relative_position_bias = repeat(relative_position_bias, 'nH l c -> nH l (c d)', d=ratio)

        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            mask = repeat(mask, 'nW m n -> nW m (n d)', d=ratio)
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N * ratio) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N * ratio)
            attn0 = self.softmax(attn)
            attn1 = self.relu(attn) ** 2
        else:
            attn0 = self.softmax(attn)
            attn1 = self.relu(attn) ** 2
        w1 = torch.exp(self.w[0]) / torch.sum(torch.exp(self.w))
        w2 = torch.exp(self.w[1]) / torch.sum(torch.exp(self.w))
        attn = attn0 * w1 + attn1 * w2
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


def window_partition(x, window_size):

    B, H, W, C = x.shape
    Wh, Ww = window_size
    assert H % Wh == 0 and W % Ww == 0, f"Feature map size ({H},{W}) must be divisible by window size ({Wh},{Ww})"
    x = x.view(B, H // Wh, Wh, W // Ww, Ww, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, Wh * Ww, C)
    return windows

def window_reverse(windows, window_size, H, W):

    Wh, Ww = window_size
    B = int(windows.shape[0] / (H * W / Wh / Ww))
    x = windows.view(B, H // Wh, W // Ww, Wh, Ww, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x
class ChannelAttentionModule(nn.Module):
    def __init__(self, in_channels, reduction=4):
        super(ChannelAttentionModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttentionModule(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttentionModule, self).__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)
class GatedMSAA(nn.Module):
    def __init__(self, in1, in2, in3, out_channels, factor=4.0):
        super(GatedMSAA, self).__init__()
        in1 = int(in1)
        in2 = int(in2)
        in3 = int(in3)
        out_channels = int(out_channels)
        self.dim = int(out_channels // factor)  # ����Ϊ������

        # ͶӰ��ͳһͨ����
        self.down1 = nn.Conv2d(in1, self.dim, 1)
        self.down2 = nn.Conv2d(in2, self.dim, 1)
        self.down3 = nn.Conv2d(in3, self.dim, 1)

        # ��߶Ⱦ��
        self.conv_3x3 = nn.Conv2d(self.dim, self.dim, 3, padding=1)
        self.conv_5x5 = nn.Conv2d(self.dim, self.dim, 5, padding=2)
        self.conv_7x7 = nn.Conv2d(self.dim, self.dim, 7, padding=3)

        # �ſ��ں�����
        self.gate = nn.Sequential(
            nn.Conv2d(self.dim * 3, self.dim, 1, bias=False),  # ѹ��ͨ��
            nn.BatchNorm2d(self.dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.dim, self.dim * 3, 1, bias=False),  # Ϊÿ����������Ȩ��
            nn.Sigmoid()  # ��� [0,1] ��Χ��Ȩ��
        )

        # ͨ���Ϳռ�ע����
        self.ca = ChannelAttentionModule(self.dim)
        self.sa = SpatialAttentionModule()

        # �ںϺ����
        self.fusion_conv = nn.Conv2d(self.dim, self.dim, 1)
        self.up = nn.Conv2d(self.dim, out_channels, 1)

    def forward(self, x1, x2, x4):
        # ͶӰ��ͳһͨ���������ж�߶Ⱦ��
        x1 = self.conv_3x3(self.down1(x1))  # [B, dim, H, W]
        x2 = self.conv_5x5(self.down2(x2))  # [B, dim, H, W]
        x4 = self.conv_7x7(self.down3(x4))  # [B, dim, H, W]

        # ƴ���������������ſ�Ȩ��
        f = torch.cat([x1, x2, x4], dim=1)  # [B, dim*3, H, W]
        gates = self.gate(f)  # [B, dim*3, H, W]

        # ���ſ�Ȩ�ز��Ϊ��������
        g1, g2, g3 = torch.split(gates, self.dim, dim=1)  # ÿ�� [B, dim, H, W]

        # �ſ��ںϣ���Ȩ����
        f = g1 * x1 + g2 * x2 + g3 * x4  # [B, dim, H, W]

        # Ӧ��ͨ���Ϳռ�ע����
        f = f * self.ca(f)
        f = f * self.sa(f)

        # �ںϺ����
        f = self.fusion_conv(f)
        f = self.up(f)
        return f

class MSAA(nn.Module):
    def __init__(self, in1, in2, in3, out_channels, factor=4.0):
        super(MSAA, self).__init__()
        in1 = int(in1)
        in2 = int(in2)
        in3 = int(in3)
        out_channels = int(out_channels)
        dim = int(out_channels // factor)

        self.down1 = nn.Conv2d(in1, dim, 1)
        self.down2 = nn.Conv2d(in2, dim, 1)
        self.down3 = nn.Conv2d(in3, dim, 1)

        self.conv_3x3 = nn.Conv2d(dim, dim, 3, padding=1)
        self.conv_5x5 = nn.Conv2d(dim, dim, 5, padding=2)
        self.conv_7x7 = nn.Conv2d(dim, dim, 7, padding=3)

        self.ca = ChannelAttentionModule(dim * 3)
        self.sa = SpatialAttentionModule()
        self.fusion_conv = nn.Conv2d(dim * 3, dim, 1)
        self.up = nn.Conv2d(dim, out_channels, 1)


    def forward(self, x1, x2, x4):
        x1 = self.conv_3x3(self.down1(x1))
        x2 = self.conv_5x5(self.down2(x2))
        x4 = self.conv_7x7(self.down3(x4))

        f = torch.cat([x1, x2, x4], dim=1)
        f = f * self.ca(f)
        f = f * self.sa(f)
        f = self.fusion_conv(f)
        f = self.up(f)
        return f


def flops_selective_scan_ref(B=1, L=256, D=768, N=16, with_D=True, with_Z=False, with_Group=True, with_complex=False):
    """
    u: r(B D L)
    delta: r(B D L)
    A: r(D N)
    B: r(B N L)
    C: r(B N L)
    D: r(D)
    z: r(B D L)
    delta_bias: r(D), fp32
    
    ignores:
        [.float(), +, .softplus, .shape, new_zeros, repeat, stack, to(dtype), silu] 
    """
    import numpy as np
    
    # fvcore.nn.jit_handles
    def get_flops_einsum(input_shapes, equation):
        np_arrs = [np.zeros(s) for s in input_shapes]
        optim = np.einsum_path(equation, *np_arrs, optimize="optimal")[1]
        for line in optim.split("\n"):
            if "optimized flop" in line.lower():
                # divided by 2 because we count MAC (multiply-add counted as one flop)
                flop = float(np.floor(float(line.split(":")[-1]) / 2))
                return flop
    

    assert not with_complex

    flops = 0 # below code flops = 0
    if False:
        ...
        """
        dtype_in = u.dtype
        u = u.float()
        delta = delta.float()
        if delta_bias is not None:
            delta = delta + delta_bias[..., None].float()
        if delta_softplus:
            delta = F.softplus(delta)
        batch, dim, dstate = u.shape[0], A.shape[0], A.shape[1]
        is_variable_B = B.dim() >= 3
        is_variable_C = C.dim() >= 3
        if A.is_complex():
            if is_variable_B:
                B = torch.view_as_complex(rearrange(B.float(), "... (L two) -> ... L two", two=2))
            if is_variable_C:
                C = torch.view_as_complex(rearrange(C.float(), "... (L two) -> ... L two", two=2))
        else:
            B = B.float()
            C = C.float()
        x = A.new_zeros((batch, dim, dstate))
        ys = []
        """

    flops += get_flops_einsum([[B, D, L], [D, N]], "bdl,dn->bdln")
    if with_Group:
        flops += get_flops_einsum([[B, D, L], [B, N, L], [B, D, L]], "bdl,bnl,bdl->bdln")
    else:
        flops += get_flops_einsum([[B, D, L], [B, D, N, L], [B, D, L]], "bdl,bdnl,bdl->bdln")
    if False:
        ...
        """
        deltaA = torch.exp(torch.einsum('bdl,dn->bdln', delta, A))
        if not is_variable_B:
            deltaB_u = torch.einsum('bdl,dn,bdl->bdln', delta, B, u)
        else:
            if B.dim() == 3:
                deltaB_u = torch.einsum('bdl,bnl,bdl->bdln', delta, B, u)
            else:
                B = repeat(B, "B G N L -> B (G H) N L", H=dim // B.shape[1])
                deltaB_u = torch.einsum('bdl,bdnl,bdl->bdln', delta, B, u)
        if is_variable_C and C.dim() == 4:
            C = repeat(C, "B G N L -> B (G H) N L", H=dim // C.shape[1])
        last_state = None
        """
    
    in_for_flops = B * D * N   
    if with_Group:
        in_for_flops += get_flops_einsum([[B, D, N], [B, D, N]], "bdn,bdn->bd")
    else:
        in_for_flops += get_flops_einsum([[B, D, N], [B, N]], "bdn,bn->bd")
    flops += L * in_for_flops 
    if False:
        ...
        """
        for i in range(u.shape[2]):
            x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
            if not is_variable_C:
                y = torch.einsum('bdn,dn->bd', x, C)
            else:
                if C.dim() == 3:
                    y = torch.einsum('bdn,bn->bd', x, C[:, :, i])
                else:
                    y = torch.einsum('bdn,bdn->bd', x, C[:, :, :, i])
            if i == u.shape[2] - 1:
                last_state = x
            if y.is_complex():
                y = y.real * 2
            ys.append(y)
        y = torch.stack(ys, dim=2) # (batch dim L)
        """

    if with_D:
        flops += B * D * L
    if with_Z:
        flops += B * D * L
    if False:
        ...
        """
        out = y if D is None else y + u * rearrange(D, "d -> d 1")
        if z is not None:
            out = out * F.silu(z)
        out = out.to(dtype=dtype_in)
        """
    
    return flops


class PatchEmbed2D(nn.Module):
    """
    Image to Patch Embedding layer
    
    Transforms input image into non-overlapping patches and projects them to embedding dimension.
    
    Args:
        patch_size (int): Size of patches (default: 4)
        in_chans (int): Number of input channels (default: 3 for RGB images)
        embed_dim (int): Output embedding dimension (default: 96)
        norm_layer (nn.Module, optional): Normalization layer to apply after embedding (default: None)
    """
    def __init__(self, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None, **kwargs):
        super().__init__()
        # Handle both int and tuple patch sizes
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)
            
        # Projection layer - maps from image space to embedding space
        # Non-overlapping patches using stride=patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        
        # Optional normalization layer
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        """
        Forward pass for patch embedding
        
        Args:
            x: Input tensor of shape [B, C, H, W]
            
        Returns:
            x: Embedded patches of shape [B, H/patch_size, W/patch_size, embed_dim]
        """
        # Project image to embedded patches using convolution
        # Input: [B, C, H, W] -> Output: [B, embed_dim, H/patch_size, W/patch_size]
        x = self.proj(x)
        
        # Rearrange to [B, H/patch_size, W/patch_size, embed_dim] format
        x = x.permute(0, 2, 3, 1)
        
        # Apply normalization if specified
        if self.norm is not None:
            x = self.norm(x)
            
        return x


class PatchMerging2D(nn.Module):
    """
    Patch Merging Layer
    
    Merges 2x2 neighboring patches into one, reducing resolution by 2x
    while increasing channel dimension by 2x.
    
    Args:
        dim (int): Number of input channels
        norm_layer (nn.Module): Normalization layer (default: nn.LayerNorm)
    """
    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        
        # Linear projection to reduce channels after concatenation
        # Input: 4*dim channels (from 4 patches), Output: 2*dim channels
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        
        # Normalization layer for the concatenated features
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        """
        Forward pass for patch merging
        
        Args:
            x: Input tensor of shape [B, H, W, C]
            
        Returns:
            x: Merged patches of shape [B, H/2, W/2, 2C]
        """
        B, H, W, C = x.shape

        # Handle odd dimensions by trimming if needed
        SHAPE_FIX = [-1, -1]
        if (W % 2 != 0) or (H % 2 != 0):
            #print(f"Warning, x.shape {x.shape} is not match even ===========", flush=True)
            SHAPE_FIX[0] = H // 2
            SHAPE_FIX[1] = W // 2

        # Extract patches in 2x2 grid pattern
        x0 = x[:, 0::2, 0::2, :]  # Top-left patches [B, H/2, W/2, C]
        x1 = x[:, 1::2, 0::2, :]  # Bottom-left patches [B, H/2, W/2, C]
        x2 = x[:, 0::2, 1::2, :]  # Top-right patches [B, H/2, W/2, C]
        x3 = x[:, 1::2, 1::2, :]  # Bottom-right patches [B, H/2, W/2, C]

        # Handle odd dimensions by trimming the extracted patches
        if SHAPE_FIX[0] > 0:
            x0 = x0[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]
            x1 = x1[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]
            x2 = x2[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]
            x3 = x3[:, :SHAPE_FIX[0], :SHAPE_FIX[1], :]
        
        # Concatenate all patches along feature dimension
        x = torch.cat([x0, x1, x2, x3], -1)  # [B, H/2, W/2, 4*C]
        
        # Reshape to ensure proper dimensions
        x = x.view(B, H//2, W//2, 4 * C)  # [B, H/2, W/2, 4*C]

        # Apply normalization and dimensionality reduction
        x = self.norm(x)          # Normalize across feature dimension
        x = self.reduction(x)     # Project from 4*C to 2*C channels

        return x
    

class PatchExpand2D(nn.Module):
    """
    Patch Expansion Layer for decoder
    
    Expands patches by upsampling resolution by 2x while reducing feature dimension.
    Used in the decoder path of the U-Net.
    
    Args:
        dim (int): Number of input channels (automatically multiplied by 2 for skip connections)
        dim_scale (int): Upsampling scale factor (default: 2)
        norm_layer (nn.Module): Normalization layer (default: nn.LayerNorm)
    """
    def __init__(self, dim, dim_scale=2, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim*2          # Double input dimension for skip connections
        self.dim_scale = dim_scale
        
        # Linear projection to expand spatial dimensions
        # Maps from dim*2 to dim*2*scale^2 channels, which will be reorganized to increase resolution
        self.expand = nn.Linear(self.dim, dim_scale*self.dim, bias=False)
        
        # Normalization layer for the expanded features
        self.norm = norm_layer(self.dim // dim_scale)

    def forward(self, x):
        """
        Forward pass for patch expansion
        
        Args:
            x: Input tensor of shape [B, H, W, C]
            
        Returns:
            x: Expanded patches of shape [B, H*scale, W*scale, C/(scale^2)]
        """
        B, H, W, C = x.shape
        
        # Linear projection to expand channels
        x = self.expand(x)  # [B, H, W, C*scale^2]

        # Rearrange from channel dimension to spatial dimensions
        # Reshape from [B, H, W, C*scale^2] to [B, H*scale, W*scale, C/scale^2]
        x = rearrange(x, 'b h w (p1 p2 c)-> b (h p1) (w p2) c', 
                     p1=self.dim_scale, p2=self.dim_scale, c=C//self.dim_scale)
        
        # Apply normalization
        x= self.norm(x)

        return x
    

class Final_PatchExpand2D(nn.Module):
    """
    Final Patch Expansion Layer
    
    Similar to PatchExpand2D but used for the final upsampling to original resolution,
    typically with a larger scale factor (default: 4).
    
    Args:
        dim (int): Number of input channels
        dim_scale (int): Upsampling scale factor (default: 4)
        norm_layer (nn.Module): Normalization layer (default: nn.LayerNorm)
    """
    def __init__(self, dim, dim_scale=4, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.dim_scale = dim_scale
        
        # Linear projection to expand spatial dimensions
        # Maps from dim to dim*scale^2 channels, which will be reorganized to increase resolution
        self.expand = nn.Linear(self.dim, dim_scale*self.dim, bias=False)
        
        # Normalization layer for the expanded features
        self.norm = norm_layer(self.dim // dim_scale)

    def forward(self, x):
        """
        Forward pass for final patch expansion
        
        Args:
            x: Input tensor of shape [B, H, W, C]
            
        Returns:
            x: Expanded patches of shape [B, H*scale, W*scale, C/(scale^2)]
        """
        B, H, W, C = x.shape
        
        # Linear projection to expand channels
        x = self.expand(x)  # [B, H, W, C*scale^2]

        # Rearrange from channel dimension to spatial dimensions
        # Reshape from [B, H, W, C*scale^2] to [B, H*scale, W*scale, C/scale^2]
        x = rearrange(x, 'b h w (p1 p2 c)-> b (h p1) (w p2) c', 
                     p1=self.dim_scale, p2=self.dim_scale, c=C//self.dim_scale)
        
        # Apply normalization
        x= self.norm(x)

        return x


class SS2D(nn.Module):
    def __init__(
        self,
        d_model,              # Input dimension
        d_state=16,           # State dimension
        # d_state="auto",     # Commented auto state calculation
        d_conv=3,             # Convolution kernel size
        expand=2,             # Channel expansion factor
        dt_rank="auto",       # Rank for delta (timescale) projection
        dt_min=0.001,         # Minimum delta value
        dt_max=0.1,           # Maximum delta value
        dt_init="random",     # Delta initialization method
        dt_scale=1.0,         # Scale factor for delta initialization
        dt_init_floor=1e-4,   # Minimum value for delta initialization
        dropout=0.,           # Dropout rate
        conv_bias=True,       # Whether to use bias in convolution
        bias=False,           # Whether to use bias in linear projections
        device=None,          # Device to initialize parameters on
        dtype=None,           # Data type for parameters
        **kwargs,
    ):
        """
        2D State Space model (SS2D) - A VMamba block for 2D image data
        
        This implements a state space model that processes 2D data with four scanning directions:
        horizontal, vertical, and their reversed versions.
        """
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        
        # Store model dimensions
        self.d_model = d_model        # Input feature dimension
        self.d_state = d_state        # State dimension
        # self.d_state = math.ceil(self.d_model / 6) if d_state == "auto" else d_model  # Automatic state dimension (commented)
        self.d_conv = d_conv          # Kernel size for depthwise convolution
        self.expand = expand          # Channel expansion factor
        self.d_inner = int(self.expand * self.d_model)  # Expanded inner dimension
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank  # Rank for delta projection

        # Input projection: expands channels and splits into x and z branches
        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        
        # Depthwise convolution for local mixing
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,      # Depthwise convolution (one filter per channel)
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,  # Same padding
            **factory_kwargs,
        )
        self.act = nn.SiLU()  # Swish activation function

        # Create four projection layers for four scanning directions
        self.x_proj = (
            # Each projection maps from inner dimension to dt_rank + 2*d_state
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs), 
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs), 
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs), 
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs), 
        )
        # Stack the weights of the four projections into a single parameter
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))  # (K=4, N, inner)
        del self.x_proj  # Remove the original projections to save memory

        # Create four delta projection layers
        self.dt_projs = (
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
        )
        # Stack the weights and biases into single parameters
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))  # (K=4, inner, rank)
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))  # (K=4, inner)
        del self.dt_projs  # Remove the original projections to save memory
        
        # Initialize SSM parameters A and D
        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=4, merge=True)  # (K=4, D, N)
        self.Ds = self.D_init(self.d_inner, copies=4, merge=True)  # (K=4, D, N)

        # Select which selective scan implementation to use (set in forward methods)
        # self.selective_scan = selective_scan_fn
        self.forward_core = self.forward_corev0  # Default to v0 implementation

        # Output projections
        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4, **factory_kwargs):
        """
        Initialize the delta (timescale) projection.
        
        Args:
            dt_rank: Rank of the projection
            d_inner: Inner dimension size
            dt_scale: Scale factor for initialization
            dt_init: Initialization method ("constant" or "random")
            dt_min: Minimum delta value
            dt_max: Maximum delta value
            dt_init_floor: Minimum value floor for initialization
            
        Returns:
            dt_proj: Linear layer with initialized weights and bias
        """
        # Create linear projection
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)

        # Initialize weight with proper scaling
        dt_init_std = dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # Initialize bias to get softplus(bias) between dt_min and dt_max
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        
        # Inverse of softplus: log(exp(x) - 1)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
            
        # Mark bias to not be reinitialized
        dt_proj.bias._no_reinit = True
        
        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        """
        Initialize the SSM state matrix A (in log space).
        Using S4D real initialization: diagonal matrix with decreasing values.
        
        Args:
            d_state: State dimension
            d_inner: Inner dimension
            copies: Number of copies (for multi-directional scans)
            device: Device to initialize on
            merge: Whether to merge copies into a single parameter
            
        Returns:
            A_log: Parameter containing log of A values
        """
        # Initialize A with increasing values (1 to d_state)
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",  # Repeat for each feature in inner dimension
            d=d_inner,
        ).contiguous()
        
        # Convert to log space
        A_log = torch.log(A)  # Keep A_log in fp32
        
        # Create copies if needed
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)  # Merge first two dimensions
                
        # Convert to parameter and mark for no weight decay
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        """
        Initialize the skip connection parameter D.
        
        Args:
            d_inner: Inner dimension
            copies: Number of copies (for multi-directional scans)
            device: Device to initialize on
            merge: Whether to merge copies into a single parameter
            
        Returns:
            D: Parameter containing D values (initialized to ones)
        """
        # Initialize D to ones
        D = torch.ones(d_inner, device=device)
        
        # Create copies if needed
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)  # Merge dimensions
                
        # Convert to parameter and mark for no weight decay
        D = nn.Parameter(D)  # Keep in fp32
        D._no_weight_decay = True
        return D

    def forward_corev0(self, x: torch.Tensor):
        """
        Core implementation of the selective scan operation (version 0).
        Processes input in four directions and combines the results.
        
        Args:
            x: Input tensor of shape [B, C, H, W]
            
        Returns:
            Four tensors containing the results of scans in different directions
        """
        # Use the main selective_scan implementation
        self.selective_scan = selective_scan_fn
        
        B, C, H, W = x.shape
        L = H * W  # Total sequence length
        K = 4      # Number of directions
        
        # Prepare input for four scanning directions
        # 1. Stack x and transposed x (h->w and w->h scans)
        x_hwwh = torch.stack([
            x.view(B, -1, L),                           # H->W scan
            torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)  # W->H scan
        ], dim=1).view(B, 2, -1, L)
        
        # 2. Concatenate with flipped versions (for reversed scans)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)  # (b, k, d, l)

        # Project input for all directions using a single einsum operation
        # This gives delta, B, and C parameters for the scan
        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        
        # Split the projection into delta (dt), B, and C components
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        
        # Project delta values using a single einsum
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)

        # Reshape tensors for the selective scan
        xs = xs.float().view(B, -1, L)                       # (b, k*d, l)
        dts = dts.contiguous().float().view(B, -1, L)        # (b, k*d, l)
        Bs = Bs.float().view(B, K, -1, L)                    # (b, k, d_state, l)
        Cs = Cs.float().view(B, K, -1, L)                    # (b, k, d_state, l)
        Ds = self.Ds.float().view(-1)                        # (k*d)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)  # (k*d, d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)  # (k*d)

        # Perform the selective scan operation
        out_y = self.selective_scan(
            xs, dts,                  # Input and deltas 
            As, Bs, Cs, Ds, z=None,   # SSM parameters
            delta_bias=dt_projs_bias,
            delta_softplus=True,      # Apply softplus to deltas
            return_last_state=False,
        ).view(B, K, -1, L)
        assert out_y.dtype == torch.float  # Ensure output is in float32

        # Process the output for each direction
        # Extract outputs for the reversed directions and flip them back
        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        
        # Transpose the vertical scan outputs back to original shape
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)

        # Return all four directions separately
        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y

    # an alternative to forward_corev1
    def forward_corev1(self, x: torch.Tensor):
        """
        Alternative core implementation of the selective scan operation (version 1).
        Uses a different selective_scan implementation.
        
        Args:
            x: Input tensor of shape [B, C, H, W]
            
        Returns:
            Four tensors containing the results of scans in different directions
        """
        # Use the alternative selective_scan implementation
        self.selective_scan = selective_scan_fn_v1
        
        # The rest of the implementation is the same as forward_corev0
        B, C, H, W = x.shape
        L = H * W
        K = 4

        x_hwwh = torch.stack([x.view(B, -1, L), torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)], dim=1).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)  # (b, k, d, l)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)

        xs = xs.float().view(B, -1, L)  # (b, k * d, l)
        dts = dts.contiguous().float().view(B, -1, L)  # (b, k * d, l)
        Bs = Bs.float().view(B, K, -1, L)  # (b, k, d_state, l)
        Cs = Cs.float().view(B, K, -1, L)  # (b, k, d_state, l)
        Ds = self.Ds.float().view(-1)  # (k * d)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)  # (k * d, d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)  # (k * d)

        out_y = self.selective_scan(
            xs, dts, 
            As, Bs, Cs, Ds,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
        ).view(B, K, -1, L)
        assert out_y.dtype == torch.float

        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)

        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y

    def forward(self, x: torch.Tensor, **kwargs):
        """
        Forward pass through the SS2D module.
        
        Args:
            x: Input tensor of shape [B, H, W, C]
            
        Returns:
            out: Output tensor of shape [B, H, W, C]
        """
        B, H, W, C = x.shape  # Input is in BHWC format

        # Project input and split into x and z branches
        xz = self.in_proj(x)              # [B, H, W, d_inner*2]
        x, z = xz.chunk(2, dim=-1)        # x, z: [B, H, W, d_inner]

        # Rearrange x for convolution (to BCHW)
        x = x.permute(0, 3, 1, 2).contiguous()  # [B, d_inner, H, W]
        x = self.act(self.conv2d(x))            # Apply depthwise convolution and activation
        
        # Apply multi-directional selective scan
        y1, y2, y3, y4 = self.forward_core(x)   # Get results from all four directions
        assert y1.dtype == torch.float32         # Ensure correct data type
        
        # Combine results from all directions
        y = y1 + y2 + y3 + y4                   # Sum the contributions
        
        # Reshape back to BHWC format
        y = torch.transpose(y, dim0=1, dim1=2).contiguous().view(B, H, W, -1)
        
        # Apply layer normalization
        y = self.out_norm(y)
        
        # Apply gating with the z branch
        y = y * F.silu(z)                      # Element-wise multiplication with activated z
        
        # Project back to original dimension
        out = self.out_proj(y)                 # [B, H, W, C]
        
        # Apply dropout if specified
        if self.dropout is not None:
            out = self.dropout(out)
            
        return out

class SGU(nn.Module):
    def __init__(self, dim, kernel_size=3):
        super(SGU, self).__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Conv2d(dim//2, dim//2, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim//2)  # ����ͨ����

    def forward(self, x):
        B, C, H, W = x.shape
        #print("SGUx",x.shape)
        # x = x.permute(0, 2, 3, 1)  # [B, H, W, C]
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2) #  [B, C, H, W]
        # x = x.permute(0, 2, 3, 1)
        
        u, v = x.chunk(2, dim=1)  # [B, C/2, H, W]
        #print("u,v,success")
        #print("u",u.shape)
        #print("v",v.shape)

        v = self.proj(v)  # [B, C/2, H, W]
        #print("v,success")
        x = u * v  # [B, C/2, H, W]
        #print("x,success")
        x = torch.cat([x, u], dim=1)  # [B, C, H, W]���ָ�ͨ����
        #print("x,success",x.shape)
        x=x.permute(0, 2, 3, 1)  # [B, H, W, C]
        return x


# class ConvMLP(nn.Module):
#     def __init__(self, dim, hidden_dim=None, dropout=0.1):
#         super(ConvMLP, self).__init__()
#         hidden_dim = hidden_dim or dim * 4
#         self.fc1 = nn.Conv2d(dim, hidden_dim, kernel_size=1)
#         self.act = nn.GELU()
#         self.fc2 = nn.Conv2d(hidden_dim, dim, kernel_size=1)
#         self.dropout = nn.Dropout(dropout)

#     def forward(self, x):
#         x = self.fc1(x)
#         x = self.act(x)
#         x = self.dropout(x)
#         x = self.fc2(x)
#         x = self.dropout(x)
#         return x


class SGU_CsMLP(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super(SGU_CsMLP, self).__init__()
        assert dim % 2 == 0, "SGU requires even channel dimension"
        self.sgu = SGU(dim)
        #self.mlp = ConvMLP(dim, dropout=dropout)

    def forward(self, x):
        x = self.sgu(x)
        #x = self.mlp(x)
        return x
def data_transform(X):
    return 2 * X - 1.0


def inverse_data_transform(X):
    return torch.clamp((X + 1.0) / 2.0, 0.0, 1.0)


class WMB(nn.Module):
    def __init__(self, mamba_block, norm_layer=nn.LayerNorm, dim=96, dropout=0.1):
        super(WMB, self).__init__()
        self.DWT = blocks.DWT()
        self.IWT = blocks.IWT()
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)
        self.mamba = mamba_block  # e.g., SS2D or WMamba block
        self.ffn = SGU_CsMLP(dim=dim, dropout=dropout)

    def forward(self, x):
        x = x + self.mamba(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x
    def forward(self, x):
        n, c, h, w = x.shape
        x_norm = self.norm1(x)
        x_trans = data_transform(x_norm)
        x_trans = x_trans.permute(0,3,1,2)
        B, C, H, W = x_trans.shape
    
        # ----------- ����һ��padding��֤ż���ߴ� -----------
        pad_h = (8 - H % 8) % 8
        pad_w = (8 - W % 8) % 8
        if pad_h !=0 or pad_w !=0:
            x_trans = F.pad(x_trans, (0, pad_w, 0, pad_h))  # pad right and bottom
    
        # DWT
        input_dwt = self.DWT(x_trans)
        input_LL, input_high = input_dwt[:n, ...], input_dwt[n:, ...]
        #print("input_LL",input_LL.shape)
        #print("input_high",input_high.shape)
    
        # B H W C
        input_LL = input_LL.permute(0,2,3,1)
        input_high = input_high.permute(0,2,3,1)
    
        input_LL = self.mamba(input_LL)
        input_high = self.mamba(input_high)
    
        input_LL = input_LL.permute(0,3,1,2)
        input_high = input_high.permute(0,3,1,2)
    
        # IWT
        output = self.IWT(torch.cat((input_LL, input_high), dim=0))
    
        # ȥ�� padding

    
        output = inverse_data_transform(output)
        output = output.permute(0,2,3,1)
    
        # �в� + FFN
        x = x + output
        norm = self.norm2(x)
        x = x + self.ffn(norm)
    
        return x





class VSSBlock(nn.Module):
    """
    VMamba State Space Block
    
    Basic building block for VMamba networks, consisting of 
    layer normalization and a SS2D module (state space model).
    
    Args:
        hidden_dim (int): Hidden dimension of the block
        drop_path (float): Drop path rate (stochastic depth)
        norm_layer (callable): Normalization layer constructor
        attn_drop_rate (float): Attention dropout rate
        d_state (int): State dimension for the state space model
    """
    def __init__(
        self,
        dim,
        hidden_dim: int = 0,
        drop_path: float = 0,
        norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
        attn_drop_rate: float = 0,
        d_state: int = 16,
    

        **kwargs,
    ):
        super().__init__()
        # Layer normalization before SS2D
        self.ln_1 = norm_layer(hidden_dim)
        self.block = WMB(mamba_block=SS2D(
            d_model=hidden_dim, 
            dropout=attn_drop_rate, 
            d_state=d_state, 
            **kwargs
        ), norm_layer=norm_layer, dim=dim, dropout=drop_path)
        

        # SS2D module (VMamba state space model)
        # self.self_attention = SS2D(
        #     d_model=hidden_dim, 
        #     dropout=attn_drop_rate, 
        #     d_state=d_state, 
        #     **kwargs
        # )
        
        # Stochastic depth for residual connections
        self.drop_path = DropPath(drop_path)

    def forward(self, input: torch.Tensor):
        """
        Forward pass of the VSSBlock
        
        Args:
            input: Input tensor of shape [B, H, W, C]
            
        Returns:
            x: Output tensor of same shape as input
        """
        # Apply state space model with residual connection and drop path
        # Pre-normalization design: norm -> SS2D -> dropout -> residual
        x = input + self.drop_path(self.block(self.ln_1(input)))
        return x


class VSSLayer(nn.Module):
    """ 
    VMamba State Space Layer - Encoder Block
    
    A layer consisting of multiple VSSBlocks followed by optional downsampling.
    This forms the encoder part of the VMamba UNet architecture.
    
    Args:
        dim (int): Number of input channels
        depth (int): Number of VSSBlocks in this layer
        attn_drop (float): Attention dropout rate (default: 0.0)
        drop_path (float): Stochastic depth rate (default: 0.0)
        norm_layer (nn.Module): Normalization layer (default: nn.LayerNorm)
        downsample (nn.Module): Downsampling module to use at the end (default: None)
        use_checkpoint (bool): Whether to use gradient checkpointing to save memory (default: False)
        d_state (int): State dimension for the selective scan (default: 16)
    """

    def __init__(
        self, 
        dim, 
        depth, 
        attn_drop=0.,
        drop_path=0., 
        norm_layer=nn.LayerNorm, 
        downsample=None, 
        use_checkpoint=False, 
        d_state=16,
        **kwargs,
    ):
        super().__init__()
        self.dim = dim
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            VSSBlock(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                attn_drop_rate=attn_drop,
                d_state=d_state,
                dim=dim,
                drop=drop_path,
            )
            for i in range(depth)])
        
        if True: # is this really applied? Yes, but been overriden later in VSSM!
            def _init_weights(module: nn.Module):
                for name, p in module.named_parameters():
                    if name in ["out_proj.weight"]:
                        p = p.clone().detach_() # fake init, just to keep the seed ....
                        nn.init.kaiming_uniform_(p, a=math.sqrt(5))
            self.apply(_init_weights)

        if downsample is not None:
            self.downsample = downsample(dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None


    def forward(self, x):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        
        if self.downsample is not None:
            x = self.downsample(x)

        return x
    


class VSSLayer_up(nn.Module):
    """ 
    VMamba State Space Layer for Decoder - Decoder Block
    
    A layer consisting of optional upsampling followed by multiple VSSBlocks.
    This forms the decoder part of the VMamba UNet architecture.
    
    Args:
        dim (int): Number of input channels
        depth (int): Number of VSSBlocks in this layer
        attn_drop (float): Attention dropout rate (default: 0.0)
        drop_path (float): Stochastic depth rate (default: 0.0)
        norm_layer (nn.Module): Normalization layer (default: nn.LayerNorm)
        upsample (nn.Module): Upsampling module to use at the beginning (default: None)
        use_checkpoint (bool): Whether to use gradient checkpointing to save memory (default: False)
        d_state (int): State dimension for the selective scan (default: 16)
    """

    def __init__(
        self, 
        dim, 
        depth, 
        attn_drop=0.,
        drop_path=0., 
        norm_layer=nn.LayerNorm, 
        upsample=None, 
        use_checkpoint=False, 
        d_state=16,
        **kwargs,
    ):
        """
        Initialize the decoder layer.
        
        Args:
            dim: Feature dimension
            depth: Number of VMamba blocks
            attn_drop: Attention dropout rate
            drop_path: Stochastic depth rate
            norm_layer: Normalization layer constructor
            upsample: Upsampling module to use
            use_checkpoint: Whether to use gradient checkpointing
            d_state: State dimension for VMamba blocks
        """
        super().__init__()
        self.dim = dim
        self.use_checkpoint = use_checkpoint

        # Create a sequence of VMamba blocks
        self.blocks = nn.ModuleList([
            VSSBlock(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                attn_drop_rate=attn_drop,
                d_state=d_state,                 
                dim=dim,
                drop=drop_path,
            
            )
            for i in range(depth)])
        
        # Custom weight initialization for output projection
        # Note: This initialization is actually overridden later in VSSM.__init__
        if True:
            def _init_weights(module: nn.Module):
                for name, p in module.named_parameters():
                    if name in ["out_proj.weight"]:
                        p = p.clone().detach_()  # Preserve seed for reproducibility
                        nn.init.kaiming_uniform_(p, a=math.sqrt(5))
            self.apply(_init_weights)

        # Optional upsampling layer (e.g. PatchExpand2D)
        # Note: In decoder, upsampling happens at the beginning of each layer
        if upsample is not None:
            self.upsample = upsample(dim=dim, norm_layer=norm_layer)
        else:
            self.upsample = None


    def forward(self, x):
        """
        Forward pass through the decoder layer
        
        Args:
            x: Input tensor of shape [B, H, W, C]
            
        Returns:
            x: Output tensor, potentially upsampled to [B, 2H, 2W, C/2]
        """
        # Apply upsampling if specified
        # Note: In decoder, upsampling is applied BEFORE blocks (opposite of encoder)
        if self.upsample is not None:
            x = self.upsample(x)
            
        # Pass sequentially through VMamba blocks
        for blk in self.blocks:
            if self.use_checkpoint:
                # Use gradient checkpointing to save memory during training
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
                
        return x
    


class VSSM(nn.Module):
    def __init__(self, patch_size=4, in_chans=3, num_classes=1000, depths=[2, 2, 9, 2], depths_decoder=[2, 9, 2, 2],
                 dims=[96, 192, 384, 768], dims_decoder=[768, 384, 192, 96], d_state=16, drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, patch_norm=True,
                 use_checkpoint=False, **kwargs):
        """
        VMamba U-Net Segmentation Model
        
        Args:
            patch_size: Size of patches for embedding (default: 4)
            in_chans: Number of input channels (default: 3 for RGB)
            num_classes: Number of output classes for segmentation (default: 1000)
            depths: List of depths for each encoder stage (default: [2, 2, 9, 2])
            depths_decoder: List of depths for each decoder stage (default: [2, 9, 2, 2])
            dims: List of dimensions for each encoder stage (default: [96, 192, 384, 768])
            dims_decoder: List of dimensions for each decoder stage (default: [768, 384, 192, 96])
            d_state: Hidden state dimension for state space model (default: 16)
            drop_rate: Dropout rate (default: 0.0)
            attn_drop_rate: Attention dropout rate (default: 0.0)
            drop_path_rate: Stochastic depth rate (default: 0.1)
            norm_layer: Normalization layer (default: nn.LayerNorm)
            patch_norm: Apply normalization after patch embedding (default: True)
            use_checkpoint: Use gradient checkpointing to save memory (default: False)
        """
        super().__init__()
        self.num_classes = num_classes  # Number of output classes for segmentation
        self.num_layers = len(depths)   # Number of encoder/decoder layers
        self.msaa_blocks = nn.ModuleList([
            GatedMSAA(in1=768, in2=768, in3=768, out_channels=dims[3]),
            GatedMSAA(in1=384, in2=384, in3=384, out_channels=dims[2]),
            GatedMSAA(in1=192, in2=192, in3=192, out_channels=dims[1]),
        ]) 
        # If dims is an integer, generate dims list with powers of 2
        if isinstance(dims, int):
            dims = [int(dims * 2 ** i_layer) for i_layer in range(self.num_layers)]
            
        self.embed_dim = dims[0]       # Initial embedding dimension
        self.num_features = dims[-1]   # Final feature dimension
        self.dims = dims               # Store dimensions for reference

        # Patch embedding layer - converts input image to tokens
        self.patch_embed = PatchEmbed2D(
            patch_size=patch_size, 
            in_chans=in_chans, 
            embed_dim=self.embed_dim,
            norm_layer=norm_layer if patch_norm else None
        )

        # Absolute position embedding - disabled by default
        self.ape = False
        if self.ape:
            self.patches_resolution = self.patch_embed.patches_resolution
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, *self.patches_resolution, self.embed_dim))
            trunc_normal_(self.absolute_pos_embed, std=.02)
        self.pos_drop = nn.Dropout(p=drop_rate)

        # Generate drop path rates for encoder and decoder
        # Higher drop path rates for deeper layers
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  
        # Reversed drop path rates for decoder
        dpr_decoder = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths_decoder))][::-1]

        # Create encoder layers
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            # Calculate drop path rates for this layer
            layer_dpr = dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])]
            
            # Create VMamba encoder layer
            layer = VSSLayer(
                dim=dims[i_layer],                 # Feature dimension for this layer
                depth=depths[i_layer],             # Number of blocks in this layer
                # Calculate d_state if None, otherwise use provided value
                d_state=math.ceil(dims[0] / 6) if d_state is None else d_state,
                drop=drop_rate,                    # Dropout rate
                attn_drop=attn_drop_rate,          # Attention dropout rate
                drop_path=layer_dpr,               # Stochastic depth drop rate
                norm_layer=norm_layer,             # Normalization layer
                # Add downsampling except for the last layer
                downsample=PatchMerging2D if (i_layer < self.num_layers - 1) else None,
                use_checkpoint=use_checkpoint,     # Gradient checkpointing
            )
            self.layers.append(layer)
        #Create bottleneck layer
        # self.bottleneck=nn.ModuleList()
        # layer=
        self.bottleneck_attn = WindowAttention_sparse(
            dim=dims[-1],  # 768
            win_size=(8, 8),  # �ɸ���ʵ�ʷֱ��ʵ���
            num_heads=8,
            token_projection='linear',
            qkv_bias=True,
            attn_drop=attn_drop_rate,
            proj_drop=drop_rate
        )
        # self.bottleneck_attn = CBAM(channels=dims[-1], reduction=4)  # dims[-1] = 768
        # Create decoder layers
        self.layers_up = nn.ModuleList()
        for i_layer in range(self.num_layers):
            # Calculate drop path rates for this decoder layer
            layer_dpr_decoder = dpr_decoder[sum(depths_decoder[:i_layer]):sum(depths_decoder[:i_layer + 1])]
            
            # Create VMamba decoder layer
            layer = VSSLayer_up(
                dim=dims_decoder[i_layer],         # Feature dimension for this layer
                depth=depths_decoder[i_layer],     # Number of blocks in this layer
                # Calculate d_state if None, otherwise use provided value
                d_state=math.ceil(dims[0] / 6) if d_state is None else d_state,
                drop=drop_rate,                    # Dropout rate
                attn_drop=attn_drop_rate,          # Attention dropout rate
                drop_path=layer_dpr_decoder,       # Stochastic depth drop rate
                norm_layer=norm_layer,             # Normalization layer
                # Add upsampling except for the first layer
                upsample=PatchExpand2D if (i_layer != 0) else None,
                use_checkpoint=use_checkpoint,     # Gradient checkpointing
            )
            self.layers_up.append(layer)

        # Final upsampling layer to restore original resolution
        self.final_up = Final_PatchExpand2D(
            dim=dims_decoder[-1],      # Input dimension
            dim_scale=4,               # Scale factor (4x upsampling)
            norm_layer=norm_layer      # Normalization layer
        )
        
        # Final 1x1 convolution to map features to classes
        self.final_conv = nn.Conv2d(dims_decoder[-1]//4, num_classes, 1)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module):
        """
        Initialize the weights of the model.
        
        Notes:
            - Linear layers: weights initialized with truncated normal (std=0.02), bias initialized to zero
            - LayerNorm: bias initialized to zero, weight initialized to one
            - VSSBlock initialization is overridden by this function
            - Conv2D is not explicitly initialized here
        """
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        """
        Returns a set of parameter names that should not have weight decay applied.
        This is typically used for position embeddings.
        """
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        """
        Returns a set of parameter name keywords that should not have weight decay applied.
        """
        return {'relative_position_bias_table'}

    def forward_features(self, x):
        """
        Forward pass through the encoder part of the model.
        
        Args:
            x: Input tensor [B, C, H, W]
            
        Returns:
            x: Encoded features
            skip_list: List of intermediate features for skip connections
        """
        skip_list = []  # Store intermediate features for skip connections
        
        # Patch embedding
        x = self.patch_embed(x)  # [B, H/patch_size, W/patch_size, embed_dim]
        
        # Add position embedding if enabled
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)

        # Process through encoder layers
        for layer in self.layers:
            skip_list.append(x)  # Save feature for skip connection
            x = layer(x)         # Apply encoder layer
        B, H, W, C = x.shape
        x = window_partition(x, self.bottleneck_attn.win_size)  # [B*num_windows, Wh*Ww, C]
        x = self.bottleneck_attn(x)  # [B*num_windows, Wh*Ww, C]
        
        x = window_reverse(x, self.bottleneck_attn.win_size, H, W)  # [B, H, W, C]
        return x, skip_list
    
    def forward_features_up(self, x, skip_list):
        """
        Forward pass through the decoder part of the model.
        
        Args:
            x: Encoded features from the encoder
            skip_list: List of skip connections from the encoder
            
        Returns:
            x: Decoded features
        """
        # Process through decoder layers
        for inx, layer_up in enumerate(self.layers_up):
            if inx == 0:
                # First decoder layer doesn't use skip connection
                x = layer_up(x)
            else:
                if inx == 1:
                    x1 = skip_list[-inx]
                    x2 = skip_list[-inx]
                    x4 = skip_list[-inx]
                elif inx == 2:
                    x1 = skip_list[-inx]
                    x2 = skip_list[-inx]
                    x4 = skip_list[-inx]
                elif inx == 3:
                    x1 = skip_list[-inx]
                    x2 = skip_list[-inx]
                    x4 = skip_list[-inx]
                target_size = x2.shape[1:3]  # (H, W)
                def align(tensor):
                    return F.interpolate(tensor, size=target_size, mode="bilinear", align_corners=False)
                x1 = align(x1.permute(0, 3, 1, 2))
                x4 = align(x4.permute(0, 3, 1, 2))
                #print("x1 shape",x1.shape)
                #print("x2 shape",x2.shape)
                #print("x4 shape",x4.shape)
                #fused = self.msaa_blocks[inx - 1](x1.permute(0, 3, 1, 2), x2.permute(0, 3, 1, 2), x4.permute(0, 3, 1, 2))
                fused = self.msaa_blocks[inx - 1](x1, x2.permute(0, 3, 1, 2), x4)
                #print("fused shape",fused.shape)
                fused = fused.permute(0, 2, 3, 1)          # ת�� BHWC
                #print(fused.shape)
                #print(x.shape)
                x = layer_up(x + fused)                  # �� skip ���ӣ�Ȼ��ͨ�� decoder ��
        return x
        #     else:
        #         # Add skip connection (using reversed indexing)
        #         x = layer_up(x + skip_list[-inx])

        # return x
    
    def forward_final(self, x):
        """
        Final processing to produce segmentation output.
        
        Args:
            x: Decoded features
            
        Returns:
            x: Final segmentation output [B, num_classes, H, W]
        """
        # Final upsampling to restore original resolution
        x = self.final_up(x)  # [B, H, W, C/16]
        
        # Convert to BCHW format for convolution
        x = x.permute(0, 3, 1, 2)  # [B, C/16, H, W]
        
        # Final 1x1 convolution to predict class logits
        x = self.final_conv(x)  # [B, num_classes, H, W]
        
        return x

    def forward_backbone(self, x):
        """
        Forward pass through just the encoder (backbone) part.
        Useful for feature extraction.
        
        Args:
            x: Input tensor [B, C, H, W]
            
        Returns:
            x: Encoded features
        """
        # Patch embedding
        x = self.patch_embed(x)
        
        # Add position embedding if enabled
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)

        # Process through encoder layers
        for layer in self.layers:
            x = layer(x)
            
        return x

    def forward(self, x):
        """
        Full forward pass through the model.
        
        Args:
            x: Input tensor [B, C, H, W]
            
        Returns:
            x: Segmentation output [B, num_classes, H, W]
        """
        # Encoder path
        x, skip_list = self.forward_features(x)
        
        # Decoder path with skip connections
        x = self.forward_features_up(x, skip_list)
        
        # Final prediction
        x = self.forward_final(x)
        
        return x




    


