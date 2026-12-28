"""CF-CASSI model with one final parameter estimation module (PEM).

Dependencies: PyTorch, einops, ptwt and mamba-ssm (Mamba v1).
For a 256 x 256 scene with C encoded wavelengths and a two-pixel shift,
y is [B, 256, 256 + 2*(C-1)]. Supply the shifted mask Phi [B,C,H,Wdet]
and its diagonal energy Phi_s [B,H,Wdet] on the same device as y.

    net = CoSF(dim=28, num_iterations=3).to(y.device)
    nodes, coeff = net(y, (Phi, Phi_s), wavelengths.diff())
    dense = evaluate_spectrum(nodes, coeff, wavelengths, queries)

Use increasing wavelengths, in the same units as queries. The final denoiser
provides the knot values. The PEM sees the full detector width before cropping.
Additional wavelength queries reuse the coefficients without rerunning the network.
"""
import torch.nn as nn
import torch
import torch.nn.functional as F
import math
import warnings
from torch import einsum
from einops import rearrange, repeat
import ptwt

class MambaLayer(nn.Module):
    def __init__(self, input_dim, output_dim, d_state=16, d_conv=4, expand=2, SSAS=None):
        super().__init__()
        from mamba_ssm import Mamba
        self.SSAS = SSAS
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.norm = nn.LayerNorm(input_dim)
        self.mamba = Mamba(
            d_model=input_dim,  # Model dimension d_model
            d_state=d_state,  # SSM state expansion factor
            d_conv=d_conv,  # Local convolution width
            expand=expand,  # Block expansion factor
        )
        self.proj = nn.Linear(input_dim, output_dim)
        self.skip_scale = nn.Parameter(torch.ones(1))

    def forward(self, x):
        x = rearrange(x, 'b h w c -> ' + self.SSAS)
        if x.dtype == torch.float16:
            x = x.type(torch.float32)
        B, C = x.shape[:2]
        assert C == self.input_dim
        n_tokens = x.shape[2:].numel()
        img_dims = x.shape[2:]
        x_flat = x.reshape(B, C, n_tokens).contiguous().transpose(-1, -2)
        x_norm = self.norm(x_flat)

        x_mamba = self.mamba(x_norm) + self.skip_scale * x_norm

        x_mamba = self.norm(x_mamba)
        x_mamba = self.proj(x_mamba)
        out = x_mamba.transpose(-1, -2).reshape(B, self.output_dim, *img_dims).contiguous()
        out = rearrange(out, self.SSAS +' -> b h w c')
        return out

def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    def norm_cdf(x):
        return (1. + math.erf(x / math.sqrt(2.))) / 2.

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        warnings.warn("mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "
                      "The distribution of values may be incorrect.",
                      stacklevel=2)
    with torch.no_grad():
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * l - 1, 2 * u - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor

def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    # type: (Tensor, float, float, float, float) -> Tensor
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)

class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, *args, **kwargs):
        x = self.norm(x)
        return self.fn(x, *args, **kwargs)

class GELU(nn.Module):
    def forward(self, x):
        return F.gelu(x)

class HS_MSA(nn.Module):
    def __init__(
            self,
            dim,
            window_size=(8, 8),
            dim_head=28,
            heads=8,
            only_local_branch=False,
            spectral_banch=False,
            spatial_banch = True,
            mode=None
    ):
        super().__init__()
        index = int(math.log2(heads))
        self.index = index
        self.dim = dim
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.window_size = window_size
        self.only_local_branch = only_local_branch
        self.spectral_banch = spectral_banch
        self.spatial_banch = spatial_banch
        self.pre_attention = True
        h, w = 256 // self.heads, 320 // self.heads


        if spectral_banch:
            inner_dim = dim_head * heads
            self.num_heads = heads
            self.to_q = nn.Linear(dim, inner_dim, bias=False)
            self.to_kv = nn.Linear(dim, (inner_dim) * 2, bias=False)
            self.to_out = nn.Linear(inner_dim, dim)

        # position embedding
        if spatial_banch:
            if only_local_branch:
                seq_l = window_size[0] * window_size[1]
                self.pos_emb = nn.Parameter(torch.Tensor(1, heads, seq_l, seq_l))
                trunc_normal_(self.pos_emb)
            else:
                seq_l1 = window_size[0] * window_size[1]
                self.pos_emb1 = nn.Parameter(torch.Tensor(1, 1, heads//2, seq_l1, seq_l1))
                seq_l2 = h*w//seq_l1
                self.pos_emb2 = nn.Parameter(torch.Tensor(1, 1, heads//2, seq_l2, seq_l2))
                trunc_normal_(self.pos_emb1)
                trunc_normal_(self.pos_emb2)
            inner_dim = dim_head * heads
            self.num_heads = heads
            self.to_q = nn.Linear(dim, inner_dim, bias=False)
            self.to_kv = nn.Linear(dim, (inner_dim) * 2, bias=False)
            self.to_out = nn.Linear(inner_dim, dim)
            self.to_q1 = nn.Linear(dim, inner_dim, bias=False)
            self.to_kv1 = nn.Linear(dim, (inner_dim) * 2, bias=False)

            self.q_down = nn.Linear(int((2**(3-index))**2), 1)
            self.k_down = nn.Linear(int((2**(3-index))**2), 1)

            # self.q_down = nn.AvgPool2d(int(2**(3-index)),int(2**(3-index)))
            # self.k_down = nn.AvgPool2d(int(2**(3-index)),int(2**(3-index)))
            if index !=0:
                self.ref = nn.Conv2d(3, 6*index-3, 1, padding=0, bias=True)
            self.rgb_down = nn.AvgPool2d(int(2 ** index), int(2 ** index))

            self.to_out1 = nn.Linear(inner_dim, dim)
            self.to_out2 = nn.Linear(inner_dim, dim)
            self.to_out3 = nn.Linear(inner_dim, dim)
            self.to_out4 = nn.Linear(inner_dim, dim)

        index = int(math.log2(heads))
        if mode=='b w c h'or mode=='b w h c':
            dim_mamba = 320//int(2 ** index)
        elif mode=='b h w c'or mode=='b h c w':
            dim_mamba = 256//int(2 ** index)
        else:
            dim_mamba = dim

        self.mamba = MambaLayer(input_dim=dim_mamba, output_dim=dim_mamba, SSAS=mode)

        self.conv_out = nn.Conv3d(1, out_channels=1, kernel_size=5, stride=1, padding=2, bias=True)

    def forward(self, x):
        """
        x: [b,h,w,c]
        return out: [b,h,w,c]
        """
        b, h, w, c = x.shape
        w_size = self.window_size
        assert h % w_size[0] == 0 and w % w_size[1] == 0, 'fmap dimensions must be divisible by the window size'

        if self.spectral_banch:
            x_inp = x
            _, _, _, c1 = x_inp.shape
            x_in = x.reshape(b, h * w, c)
            q_inp = self.to_q(x_in)
            k_inp, v_inp = self.to_kv(x_in).chunk(2, dim=-1)
            q, k = map(lambda t: rearrange(t, 'b (h w) d -> b d h w', h=h, w=w), (q_inp, k_inp))
            q, k = map(lambda t: rearrange(t, 'b (h d) h_in w_in -> b h (h_in w_in) d', h=self.num_heads), (q, k))
            v = rearrange(v_inp, 'b n (h d) -> b h n d', h=self.num_heads)

            q = q.transpose(-2, -1)
            k = k.transpose(-2, -1)
            v = v.transpose(-2, -1)

            q = F.normalize(q, dim=-1, p=2)
            k = F.normalize(k, dim=-1, p=2)
            attn = (k @ q.transpose(-2, -1))  # A = K^T*Q
            attn = attn * self.scale
            attn = attn.softmax(dim=-1)
            x_in = attn @ v  # b,heads,d,hw
            x_in = x_in.permute(0, 3, 1, 2)  # Transpose
            x = x_in.view(b, h, w, c1)[:,:,:,:c] + x

        x = self.mamba(x) + x
        x = self.conv_out(x.unsqueeze(1)).squeeze(1)

        if self.pre_attention and self.only_local_branch:
            x_inp = rearrange(x, 'b h w c -> b c h w')
            cA, (cH, cV, cD) = ptwt.wavedec2(x_inp, 'db1', level=1, mode='constant')
            ba, ca, ha, wa = cA.shape
            # x_inp = torch.stack((cA, cH, cV, cD), dim=-1)

            hb, wb = w_size[0], w_size[1]
            pad_h = (hb - ha % hb) % hb
            pad_w = (wb - wa % wb) % wb
            cA = F.pad(cA, [0, pad_w, 0, pad_h], mode='reflect')
            _, _, h_inp, w_inp = cA.shape
            cA = rearrange(cA, 'b c (h b0) (w b1) -> (b h w) (b0 b1) c', b0=w_size[0], b1=w_size[1])
            q = self.to_q1(cA)
            k, v = self.to_kv1(cA).chunk(2, dim=-1)
            q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), (q, k, v))
            q *= self.scale
            sim = einsum('b h i d, b h j d -> b h i j', q, k)
            sim = sim + self.pos_emb
            attn = sim.softmax(dim=-1)
            cA = einsum('b h i j, b h j d -> b h i d', attn, v)
            cA = rearrange(cA, 'b h n d -> b n (h d)')
            cA = self.to_out1(cA)
            cA = rearrange(cA, '(b h w) (b0 b1) c -> b (h b0) (w b1) c', h=h_inp // w_size[0], w=w_inp // w_size[1],
                           b0=w_size[0])
            cA = cA[:, :ha, :wa, :]
            cA = rearrange(cA, 'b h w c  -> b c h w')

            cH = F.pad(cH, [0, pad_w, 0, pad_h], mode='reflect')
            _, _, h_inp, w_inp = cH.shape
            cH = rearrange(cH, 'b c (h b0) (w b1) -> (b h w) (b0 b1) c', b0=w_size[0], b1=w_size[1])
            q = self.to_q1(cH)
            k, v = self.to_kv1(cH).chunk(2, dim=-1)
            q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), (q, k, v))
            q *= self.scale
            sim = einsum('b h i d, b h j d -> b h i j', q, k)
            sim = sim + self.pos_emb
            attn = sim.softmax(dim=-1)
            cH = einsum('b h i j, b h j d -> b h i d', attn, v)
            cH = rearrange(cH, 'b h n d -> b n (h d)')
            cH = self.to_out2(cH)
            cH = rearrange(cH, '(b h w) (b0 b1) c -> b (h b0) (w b1) c', h=h_inp // w_size[0], w=w_inp // w_size[1],
                           b0=w_size[0])
            cH = cH[:, :ha, :wa, :]
            cH = rearrange(cH, 'b h w c -> b c h w')

            cV = F.pad(cV, [0, pad_w, 0, pad_h], mode='reflect')
            _, _, h_inp, w_inp = cV.shape
            cV = rearrange(cV, 'b c (h b0) (w b1) -> (b h w) (b0 b1) c', b0=w_size[0], b1=w_size[1])
            q = self.to_q1(cV)
            k, v = self.to_kv1(cV).chunk(2, dim=-1)
            q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), (q, k, v))
            q *= self.scale
            sim = einsum('b h i d, b h j d -> b h i j', q, k)
            sim = sim + self.pos_emb
            attn = sim.softmax(dim=-1)
            cV = einsum('b h i j, b h j d -> b h i d', attn, v)
            cV = rearrange(cV, 'b h n d -> b n (h d)')
            cV = self.to_out3(cV)
            cV = rearrange(cV, '(b h w) (b0 b1) c -> b (h b0) (w b1) c', h=h_inp // w_size[0], w=w_inp // w_size[1],
                           b0=w_size[0])
            cV = cV[:, :ha, :wa, :]
            cV = rearrange(cV, 'b h w c -> b c h w')

            cD = F.pad(cD, [0, pad_w, 0, pad_h], mode='reflect')
            _, _, h_inp, w_inp = cD.shape
            cD = rearrange(cD, 'b c (h b0) (w b1) -> (b h w) (b0 b1) c', b0=w_size[0], b1=w_size[1])
            q = self.to_q1(cD)
            k, v = self.to_kv1(cD).chunk(2, dim=-1)
            q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), (q, k, v))
            q *= self.scale
            sim = einsum('b h i d, b h j d -> b h i j', q, k)
            sim = sim + self.pos_emb
            attn = sim.softmax(dim=-1)
            cD = einsum('b h i j, b h j d -> b h i d', attn, v)
            cD = rearrange(cD, 'b h n d -> b n (h d)')
            cD = self.to_out4(cD)
            cD = rearrange(cD, '(b h w) (b0 b1) c -> b (h b0) (w b1) c', h=h_inp // w_size[0], w=w_inp // w_size[1],
                           b0=w_size[0])
            cD = cD[:, :ha, :wa, :]
            cD = rearrange(cD, 'b h w c -> b c h w')

            out = [cA, (cH, cV, cD)]
            out = ptwt.waverec2(out, 'db1')
            out = rearrange(out, 'b c h w -> b h w c')
        elif self.pre_attention:
            x_inp = x
            q = self.to_q(x_inp)
            k, v = self.to_kv(x_inp).chunk(2, dim=-1)
            q1, q2 = q[:, :, :, :c // 2], q[:, :, :, c // 2:]
            k1, k2 = k[:, :, :, :c // 2], k[:, :, :, c // 2:]
            v1, v2 = v[:, :, :, :c // 2], v[:, :, :, c // 2:]

            # local branch
            q1, k1, v1 = map(lambda t: rearrange(t, 'b (h b0) (w b1) c -> b (h w) (b0 b1) c',
                                                 b0=w_size[0], b1=w_size[1]), (q1, k1, v1))
            q1, k1, v1 = map(lambda t: rearrange(t, 'b n mm (h d) -> b n h mm d', h=self.heads // 2), (q1, k1, v1))
            q1 *= self.scale
            sim1 = einsum('b n h i d, b n h j d -> b n h i j', q1, k1)
            sim1 = sim1 + self.pos_emb1
            attn1 = sim1.softmax(dim=-1)
            out1 = einsum('b n h i j, b n h j d -> b n h i d', attn1, v1)
            out1 = rearrange(out1, 'b n h mm d -> b n mm (h d)')

            # non-local branch
            q2, k2, v2 = map(lambda t: rearrange(t, 'b (h b0) (w b1) c -> b (h w) (b0 b1) c',
                                                 b0=w_size[0], b1=w_size[1]), (q2, k2, v2))
            q2, k2, v2 = map(lambda t: t.permute(0, 2, 1, 3), (q2.clone(), k2.clone(), v2.clone()))
            q2, k2, v2 = map(lambda t: rearrange(t, 'b n mm (h d) -> b n h mm d', h=self.heads // 2), (q2, k2, v2))
            q2 *= self.scale
            sim2 = einsum('b n h i d, b n h j d -> b n h i j', q2, k2)
            sim2 = sim2 + self.pos_emb2
            attn2 = sim2.softmax(dim=-1)
            out2 = einsum('b n h i j, b n h j d -> b n h i d', attn2, v2)
            out2 = rearrange(out2, 'b n h mm d -> b n mm (h d)')
            out2 = out2.permute(0, 2, 1, 3)

            x = torch.cat([out1, out2], dim=-1).contiguous()


        if self.spatial_banch:
            if self.only_local_branch:
                x_inp = rearrange(x, 'b h w c -> b c h w')
                cA, (cH, cV, cD) = ptwt.wavedec2(x_inp, 'db1', level=1, mode='constant')
                ba, ca, ha, wa = cA.shape
                # x_inp = torch.stack((cA, cH, cV, cD), dim=-1)

                hb, wb = w_size[0], w_size[1]
                pad_h = (hb - ha % hb) % hb
                pad_w = (wb - wa % wb) % wb
                cA = F.pad(cA, [0, pad_w, 0, pad_h], mode='reflect')
                _, _, h_inp, w_inp = cA.shape
                cA = rearrange(cA, 'b c (h b0) (w b1) -> (b h w) (b0 b1) c', b0=w_size[0], b1=w_size[1])
                q = self.to_q1(cA)
                k, v = self.to_kv1(cA).chunk(2, dim=-1)
                q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), (q, k, v))
                q *= self.scale
                sim = einsum('b h i d, b h j d -> b h i j', q, k)
                sim = sim + self.pos_emb
                attn = sim.softmax(dim=-1)
                cA = einsum('b h i j, b h j d -> b h i d', attn, v)
                cA = rearrange(cA, 'b h n d -> b n (h d)')
                cA = self.to_out1(cA)
                cA = rearrange(cA, '(b h w) (b0 b1) c -> b (h b0) (w b1) c', h=h_inp // w_size[0], w=w_inp // w_size[1],
                               b0=w_size[0])
                cA = cA[:, :ha, :wa, :]
                cA = rearrange(cA, 'b h w c  -> b c h w')

                cH = F.pad(cH, [0, pad_w, 0, pad_h], mode='reflect')
                _, _, h_inp, w_inp = cH.shape
                cH = rearrange(cH, 'b c (h b0) (w b1) -> (b h w) (b0 b1) c', b0=w_size[0], b1=w_size[1])
                q = self.to_q1(cH)
                k, v = self.to_kv1(cH).chunk(2, dim=-1)
                q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), (q, k, v))
                q *= self.scale
                sim = einsum('b h i d, b h j d -> b h i j', q, k)
                sim = sim + self.pos_emb
                attn = sim.softmax(dim=-1)
                cH = einsum('b h i j, b h j d -> b h i d', attn, v)
                cH = rearrange(cH, 'b h n d -> b n (h d)')
                cH = self.to_out2(cH)
                cH = rearrange(cH, '(b h w) (b0 b1) c -> b (h b0) (w b1) c', h=h_inp // w_size[0], w=w_inp // w_size[1],
                               b0=w_size[0])
                cH = cH[:, :ha, :wa, :]
                cH = rearrange(cH, 'b h w c -> b c h w')

                cV = F.pad(cV, [0, pad_w, 0, pad_h], mode='reflect')
                _, _, h_inp, w_inp = cV.shape
                cV = rearrange(cV, 'b c (h b0) (w b1) -> (b h w) (b0 b1) c', b0=w_size[0], b1=w_size[1])
                q = self.to_q1(cV)
                k, v = self.to_kv1(cV).chunk(2, dim=-1)
                q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), (q, k, v))
                q *= self.scale
                sim = einsum('b h i d, b h j d -> b h i j', q, k)
                sim = sim + self.pos_emb
                attn = sim.softmax(dim=-1)
                cV = einsum('b h i j, b h j d -> b h i d', attn, v)
                cV = rearrange(cV, 'b h n d -> b n (h d)')
                cV = self.to_out3(cV)
                cV = rearrange(cV, '(b h w) (b0 b1) c -> b (h b0) (w b1) c', h=h_inp // w_size[0], w=w_inp // w_size[1],
                               b0=w_size[0])
                cV = cV[:, :ha, :wa, :]
                cV = rearrange(cV, 'b h w c -> b c h w')

                cD = F.pad(cD, [0, pad_w, 0, pad_h], mode='reflect')
                _, _, h_inp, w_inp = cD.shape
                cD = rearrange(cD, 'b c (h b0) (w b1) -> (b h w) (b0 b1) c', b0=w_size[0], b1=w_size[1])
                q = self.to_q1(cD)
                k, v = self.to_kv1(cD).chunk(2, dim=-1)
                q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), (q, k, v))
                q *= self.scale
                sim = einsum('b h i d, b h j d -> b h i j', q, k)
                sim = sim + self.pos_emb
                attn = sim.softmax(dim=-1)
                cD = einsum('b h i j, b h j d -> b h i d', attn, v)
                cD = rearrange(cD, 'b h n d -> b n (h d)')
                cD = self.to_out4(cD)
                cD = rearrange(cD, '(b h w) (b0 b1) c -> b (h b0) (w b1) c', h=h_inp // w_size[0], w=w_inp // w_size[1],
                               b0=w_size[0])
                cD = cD[:, :ha, :wa, :]
                cD = rearrange(cD, 'b h w c -> b c h w')

                out = [cA, (cH, cV, cD)]
                out = ptwt.waverec2(out, 'db1')
                out = rearrange(out, 'b c h w -> b h w c')
            else:
                x_inp = x
                q = self.to_q(x_inp)
                k, v = self.to_kv(x_inp).chunk(2, dim=-1)
                q1, q2 = q[:,:,:,:c//2], q[:,:,:,c//2:]
                k1, k2 = k[:,:,:,:c//2], k[:,:,:,c//2:]
                v1, v2 = v[:,:,:,:c//2], v[:,:,:,c//2:]

                # local branch
                q1, k1, v1 = map(lambda t: rearrange(t, 'b (h b0) (w b1) c -> b (h w) (b0 b1) c',
                                                  b0=w_size[0], b1=w_size[1]), (q1, k1, v1))
                q1, k1, v1 = map(lambda t: rearrange(t, 'b n mm (h d) -> b n h mm d', h=self.heads//2), (q1, k1, v1))
                q1 *= self.scale
                sim1 = einsum('b n h i d, b n h j d -> b n h i j', q1, k1)
                sim1 = sim1 + self.pos_emb1
                attn1 = sim1.softmax(dim=-1)
                out1 = einsum('b n h i j, b n h j d -> b n h i d', attn1, v1)
                out1 = rearrange(out1, 'b n h mm d -> b n mm (h d)')

                # non-local branch
                q2, k2, v2 = map(lambda t: rearrange(t, 'b (h b0) (w b1) c -> b (h w) (b0 b1) c',
                                                     b0=w_size[0], b1=w_size[1]), (q2, k2, v2))
                q2, k2, v2 = map(lambda t: t.permute(0, 2, 1, 3), (q2.clone(), k2.clone(), v2.clone()))
                q2, k2, v2 = map(lambda t: rearrange(t, 'b n mm (h d) -> b n h mm d', h=self.heads//2), (q2, k2, v2))
                q2 *= self.scale
                sim2 = einsum('b n h i d, b n h j d -> b n h i j', q2, k2)
                sim2 = sim2 + self.pos_emb2
                attn2 = sim2.softmax(dim=-1)
                out2 = einsum('b n h i j, b n h j d -> b n h i d', attn2, v2)
                out2 = rearrange(out2, 'b n h mm d -> b n mm (h d)')
                out2 = out2.permute(0, 2, 1, 3)

                out = torch.cat([out1,out2],dim=-1).contiguous()
                out = self.to_out(out)
                out = rearrange(out, 'b (h w) (b0 b1) c -> b (h b0) (w b1) c', h=h // w_size[0], w=w // w_size[1],
                                b0=w_size[0])
        else:
            out = x
        return out[:,:,:,:c]


class HPAB(nn.Module):
    def __init__(
            self,
            dim,
            window_size=(8, 8),
            dim_head=64,
            heads=8,
            num_blocks=2,
            mode=None
    ):
        super().__init__()
        self.blocks = nn.ModuleList([])
        for _ in range(num_blocks):
            self.blocks.append(nn.ModuleList([
                PreNorm(dim, HS_MSA(dim=dim, window_size=window_size, dim_head=dim_head, heads=heads, only_local_branch=(heads==1), mode=mode)),
                PreNorm(dim, FeedForward(dim=dim))
            ]))

    def forward(self, x):
        """
        x: [b,c,h,w]
        return out: [b,c,h,w]
        """
        x = x.permute(0, 2, 3, 1)
        for (attn, ff) in self.blocks:
            x = attn(x) + x
            x = ff(x) + x
        out = x.permute(0, 3, 1, 2)
        return out

class FeedForward(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim, dim * mult, 1, 1, bias=False),
            GELU(),
            nn.Conv2d(dim * mult, dim * mult, 3, 1, 1, bias=False, groups=dim * mult),
            GELU(),
            nn.Conv2d(dim * mult, dim, 1, 1, bias=False),
        )

    def forward(self, x):
        """
        x: [b,h,w,c]
        return out: [b,h,w,c]
        """
        out = self.net(x.permute(0, 3, 1, 2))
        return out.permute(0, 2, 3, 1)

class HPT(nn.Module):
    def __init__(self, in_dim=28, out_dim=28, dim=28, num_blocks=[1,1,1], mode=None):
        super(HPT, self).__init__()
        self.dim = dim
        self.scales = len(num_blocks)

        # Input projection
        self.embedding = nn.Conv2d(in_dim, self.dim, 3, 1, 1, bias=False)

        # Encoder
        self.encoder_layers = nn.ModuleList([])
        dim_scale = dim
        for i in range(self.scales-1):
            self.encoder_layers.append(nn.ModuleList([
                HPAB(dim=dim_scale, num_blocks=num_blocks[i], dim_head=dim, heads=dim_scale // dim, mode=mode),
                nn.Conv2d(dim_scale, dim_scale * 2, 4, 2, 1, bias=False)
            ]))
            dim_scale *= 2

        # Bottleneck
        self.bottleneck = HPAB(dim=dim_scale, dim_head=dim, heads=dim_scale // dim, num_blocks=num_blocks[-1], mode=mode)

        # Decoder
        self.decoder_layers = nn.ModuleList([])
        for i in range(self.scales-1):
            self.decoder_layers.append(nn.ModuleList([
                nn.ConvTranspose2d(dim_scale, dim_scale // 2, stride=2, kernel_size=2, padding=0, output_padding=0),
                nn.Conv2d(dim_scale, dim_scale // 2, 1, 1, bias=False),
                HPAB(dim=dim_scale // 2, num_blocks=num_blocks[self.scales - 2 - i], dim_head=dim,
                     heads=(dim_scale // 2) // dim, mode=mode),
            ]))
            dim_scale //= 2

        # Output projection
        self.mapping = nn.Conv2d(self.dim, out_dim, 3, 1, 1, bias=False)

        #### activation function
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        """
        x: [b,c,h,w]
        return out:[b,c,h,w]
        """

        b, c, h_inp, w_inp = x.shape
        hb, wb = 16, 16
        pad_h = (hb - h_inp % hb) % hb
        pad_w = (wb - w_inp % wb) % wb
        x = F.pad(x, [0, pad_w, 0, pad_h], mode='reflect')
        # Embedding
        fea = self.embedding(x)
        x = x[:,:self.dim,:,:]

        # Encoder
        fea_encoder = []
        for (HSAB, FeaDownSample) in self.encoder_layers:
            fea = HSAB(fea)
            fea_encoder.append(fea)
            fea = FeaDownSample(fea)

        # Bottleneck
        fea = self.bottleneck(fea)

        # Decoder
        for i, (FeaUpSample, Fution, HSAB) in enumerate(self.decoder_layers):
            fea = FeaUpSample(fea)
            fea = Fution(torch.cat([fea, fea_encoder[self.scales-2-i]], dim=1))
            fea = HSAB(fea)

        # Mapping
        out = self.mapping(fea) + x
        return out[:, :, :h_inp, :w_inp]

def A(x,Phi):
    temp = x*Phi
    y = torch.sum(temp,1)
    return y

def At(y,Phi):
    temp = torch.unsqueeze(y, 1).repeat(1,Phi.shape[1],1,1)
    x = temp*Phi
    return x

def shift_3d(inputs,step=2):
    [bs, nC, row, col] = inputs.shape
    for i in range(nC):
        inputs[:,i,:,:] = torch.roll(inputs[:,i,:,:], shifts=step*i, dims=2)
    return inputs

def shift_back_3d(inputs,step=2):
    [bs, nC, row, col] = inputs.shape
    for i in range(nC):
        inputs[:,i,:,:] = torch.roll(inputs[:,i,:,:], shifts=(-1)*step*i, dims=2)
    return inputs

class rgb_init(nn.Module):
    def __init__(self, dim=28, channel=128):
        super(rgb_init, self).__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
                nn.Conv2d(dim*3, channel, 1, padding=0, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(channel, dim, 1, padding=0, bias=True),
                nn.Softplus())
        self.relu = nn.ReLU(inplace=True)
    def forward(self, y, step=2):
        b, c, h, w = y.shape
        rgb3d = repeat(y, 'b c h w -> b c nc h w', nc=self.dim)
        rgb3d = rearrange(rgb3d, 'b c nc h w -> (b c) nc h w')
        # rgb3d = F.pad(rgb3d, pad=(0, (self.dim - 1) * step, 0, 0), mode='constant')
        for i in range(self.dim):
            rgb3d[:, i, :, :] = torch.roll(rgb3d[:, i, :, :], shifts=step * i, dims=2)
        rgb3d = rearrange(rgb3d, '(b c) nc h w  -> b (c nc) h w', b=b, c=c)
        rgb3d = self.mlp(rgb3d)
        rgb3d = self.relu(rgb3d)
        return rgb3d

class NoisePaNet(nn.Module):
    def __init__(self, in_nc=31, out_nc=3, channel=64):
        super(NoisePaNet, self).__init__()
        self.fution = nn.Conv2d(in_nc, channel, 1, 1, 0, bias=True)
        self.down_sample = nn.Conv2d(channel, channel, 3, (3 - 1) // 2, 1, bias=True)
        self.mlp = nn.Sequential(
                nn.Conv2d(channel, channel, 1, padding=0, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(channel, channel, 1, padding=0, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(channel, out_nc, 1, padding=0, bias=True),
                nn.Softplus())
        self.relu = nn.ReLU(inplace=True)

        self.fution1 = nn.Conv2d(3, channel, 1, 1, 0, bias=True)

        self.down_sample1 = nn.Conv2d(channel, channel, 3, (3 - 1) // 2, 1, bias=True)
        self.mlp1 = nn.Sequential(
                nn.Conv2d(channel, channel, 1, padding=0, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(channel, channel, 1, padding=0, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(channel, out_nc, 1, padding=0, bias=True),
                nn.Softplus())
        self.relu1 = nn.ReLU(inplace=True)

    def forward(self, x_mask, x_rgb):

        x = self.down_sample(self.relu(self.fution(x_mask)))
        x = self.mlp(x)

        x_rgb = self.down_sample1(self.relu1(self.fution1(x_rgb)))
        x_rgb = self.mlp1(x_rgb)

        x = x - x_rgb + 1e-6
        return x

class HyPaNet(nn.Module):
    def __init__(self, in_nc=29, out_nc=8, channel=64):
        super(HyPaNet, self).__init__()
        self.fution = nn.Conv2d(in_nc, channel, 1, 1, 0, bias=True)
        self.down_sample = nn.Conv2d(channel, channel, 3, 2, 1, bias=True)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
                nn.Conv2d(channel, channel, 1, padding=0, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(channel, channel, 1, padding=0, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(channel, out_nc, 1, padding=0, bias=True),
                nn.Softplus())
        self.relu = nn.ReLU(inplace=True)
        self.out_nc = out_nc

    def forward(self, x):
        x = self.down_sample(self.relu(self.fution(x)))
        x = self.avg_pool(x)
        x = self.mlp(x) + 1e-6
        return x[:,:self.out_nc//2,:,:], x[:,self.out_nc//2:,:,:]

class spectral2rgb(nn.Module):
    def __init__(self, in_nc=28, channel=64, out_nc=3):
        super(spectral2rgb, self).__init__()
        self.mlp = nn.Sequential(
                nn.Conv2d(in_nc, channel, 1, 1, 0, bias=True),
                nn.Conv2d(channel, channel, 1,1, padding=0, bias=True),
                nn.Conv2d(channel, out_nc, 1,1, padding=0, bias=True))
    def forward(self, x, step=2, dim=28):
        [bs, nC, row, col] = x.shape
        x = self.mlp(x)
        inputs = x.new_zeros(bs, 3, row, col)
        inputs[:, :, :, 0:col- (dim - 1) * step] = x[:, :, :, 0:col- (dim - 1) * step]
        return inputs


# class Abcd(nn.Module):
#     def __init__(self, dim =4):
#         super(Abcd, self).__init__()
#         self.to_q = nn.Linear(2 * dim, 2 * dim, bias=False)
#         self.to_kv = nn.Linear(2 * dim , 2 * dim * 2, bias=False)
#         self.to_out = nn.Linear(2*dim, dim)
#
#     def forward(self, x):
#         b, w, h, c, d = x.shape
#         x_inp = rearrange(x, 'b w h c d -> b (w h) c d')
#         q = self.to_q(x_inp)
#         k, v = self.to_kv(x_inp).chunk(2, dim=-1)
#
#         sim = einsum('b h i d, b h j d -> b h i j', q, k)
#         attn = sim.softmax(dim=-1)
#         out = einsum('b h i j, b h j d -> b h i d', attn, v)
#         out = self.to_out(out)
#         out = rearrange(out, 'b (w h) c d -> b w h c d', w=w, h=h)
#
#         return out

class Abcd(nn.Module):
    def __init__(self, dim =28):
        super(Abcd, self).__init__()
        self.to_q = nn.Linear(dim, dim, bias=True)
        self.to_kv = nn.Linear(dim, dim * 2, bias=True)
        self.to_out = nn.Linear(dim, 2*dim)

        self.to_q1 = nn.Linear(2*dim , 2*dim , bias=True)
        self.to_kv1 = nn.Linear(2*dim , 2*dim * 2, bias=True)
        self.to_out1 = nn.Linear(2*dim , 2*dim )
        self.to_out2 = nn.Linear(2*dim, dim)

    def forward(self, x):
        b, w, h, c = x.shape
        # x_inp = rearrange(x, 'b w h c -> b w h c')
        x_inp = x
        q = self.to_q(x_inp)
        k, v = self.to_kv(x_inp).chunk(2, dim=-1)

        sim = einsum('b h i d, b h j d -> b h i j', q, k)
        attn = sim.softmax(dim=-1)
        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        out = self.to_out(out)

        # x_in = rearrange(out, 'b wh c d -> b wh d c')
        q1 = self.to_q1(out)
        k1, v1 = self.to_kv1(out).chunk(2, dim=-1)
        sim1 = einsum('b h i d, b h j d -> b h i j', q1, k1)
        attn1 = sim1.softmax(dim=-1)
        out = einsum('b h i j, b h j d -> b h i d', attn1, v1)
        out = self.to_out1(out)
        out = self.to_out2(out)
        return out

class m1(nn.Module):
    def __init__(self, dim =28):
        super(m1, self).__init__()
        self.to_q = nn.Linear(dim, dim, bias=True)
        self.to_kv = nn.Linear(dim, dim * 2, bias=True)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, x):
        b, w, h, c = x.shape
        # x_inp = rearrange(x, 'b w h c -> b w h c')
        x_inp = x
        q = self.to_q(x_inp)
        k, v = self.to_kv(x_inp).chunk(2, dim=-1)

        sim = einsum('b h i d, b h j d -> b h i j', q, k)
        attn = sim.softmax(dim=-1)
        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        out = self.to_out(out)
        return out

def m2abcd(y, m, h):
    """Cubic coefficients in ascending powers of the local wavelength offset."""
    a = y[..., :-1]
    b = (y[..., 1:] - a) / h - h * (m[..., 1:] + 2 * m[..., :-1]) / 6
    c = m[..., :-1] / 2
    d = (m[..., 1:] - m[..., :-1]) / (6 * h)
    return torch.stack((a, b, c, d), dim=-1)


def evaluate_spectrum(nodes, coeff, wavelengths, queries, chunk_size=32):
    """Return [B,Q,H,W] images from [B,C,H,W] nodes and [B,H,W,C-1,4] coefficients.

    Evaluate the polynomial itself, including at knots. Use the interval on
    the right for interior knots. Queries may repeat or be out of order.
    """
    batch, channels, height, width = nodes.shape
    if coeff.shape != (batch, height, width, channels - 1, 4):
        raise ValueError("Inconsistent node and coefficient shapes.")
    w = torch.as_tensor(wavelengths, device=nodes.device, dtype=coeff.dtype)
    q = torch.as_tensor(queries, device=nodes.device, dtype=coeff.dtype)
    if w.shape != (channels,) or channels < 2 or not torch.isfinite(w).all() or not (w[1:] > w[:-1]).all():
        raise ValueError("Expected one finite, increasing wavelength per band.")
    if q.ndim != 1 or not q.numel() or chunk_size < 1:
        raise ValueError("Supply a nonempty query vector and a positive chunk size.")
    if not torch.isfinite(q).all() or (q < w[0]).any() or (q > w[-1]).any():
        raise ValueError("Wavelength queries must lie inside the encoded range.")
    a, b, c, d = coeff.unbind(-1)
    parts = []
    for query in q.split(chunk_size):
        left = torch.searchsorted(w.contiguous(), query.contiguous(), right=True)
        left = (left - 1).clamp(0, channels - 2)
        t = query - w[left]
        parts.append(((d[..., left] * t + c[..., left]) * t + b[..., left]) * t + a[..., left])
    return torch.cat(parts, dim=-1).permute(0, 3, 1, 2)


def curve_interpolation(curve, k=2):
    b, w, h, c, d = curve.shape
    curve = curve.unsqueeze(4).repeat(1, 1, 1, 1, k,1)
    return curve

class CoSF(nn.Module):
    def __init__(self, dim=28, num_iterations=3):
        super(CoSF, self).__init__()
        if not 1 <= num_iterations <= 9:
            raise ValueError("Choose between one and nine unfolding stages.")
        self.mode = ['b c h w',
                     'b w c h',
                     'b c w h',
                     'b h w c',
                     'b w h c',
                     'b h c w',
                     'b c h w',
                     'b w c h',
                     'b c w h',
                     ][:num_iterations]
        self.dim=dim
        self.para_estimator = HyPaNet(in_nc=dim, out_nc=num_iterations * 2)
        self.fution = nn.Conv2d(dim*2, dim, 1, padding=0, bias=True)
        self.fution_cassi_init = nn.Conv2d(dim*2, dim, 1, padding=0, bias=True)
        self.initial_rgb = nn.Sequential(
                nn.Conv2d(dim*3, dim, 1, padding=0, bias=True),
                nn.Conv2d(dim, dim*2, 1, padding=0, bias=True),
                nn.Conv2d(dim*2, dim, 1, padding=0, bias=True))
        self.noise_estimator = NoisePaNet(in_nc=dim, out_nc=3)
        self.spectral2rgb = spectral2rgb(in_nc=dim)
        self.z_init = nn.Conv2d(dim, dim, 1, padding=0, bias=True)

        self.num_iterations = num_iterations
        self.denoisers = nn.ModuleList([])
        for numb in range(num_iterations):
            self.denoisers.append(
                HPT(in_dim=dim+1, out_dim=dim, dim=dim, num_blocks=[1,1],mode=self.mode[numb]),
            )

        # The native LIB model applies spatial attention once. The 28-band
        # CAVE model also applies its original pre-attention pass.
        if dim == 26:
            for layer in self.denoisers.modules():
                if isinstance(layer, HS_MSA):
                    layer.pre_attention = False

        self.fusion = nn.Conv2d(dim*2, dim, 1, padding=0, bias=False)
        self.estimate_abcd = Abcd(dim=4)

        self.estimate_m = Abcd(dim=dim)
        self.estimate_m1 = m1(dim=dim)
        self.delt = nn.Linear(2*dim, dim)

    def initial_cassi(self, y, Phi):
        """
        :param y: [b,256,310]
        :param Phi: [b,28,256,310]
        :return: temp: [b,28,256,310]; alpha: [b, num_iterations]; beta: [b, num_iterations]
        """
        nC, step = self.dim, 2
        y = y / nC * 2
        bs,row,col = y.shape
        y_shift = y.new_zeros(bs, nC, row, col)
        for i in range(nC):
            y_shift[:, i, :, step * i:step * i + col - (nC - 1) * step] = y[:, :, step * i:step * i + col - (nC - 1) * step]
        z = self.fution_cassi_init(torch.cat([y_shift, Phi], dim=1))
        alpha, beta = self.para_estimator(self.fution(torch.cat([y_shift, Phi], dim=1)))
        return z, alpha, beta

    def estimate_curvature(self, z, h):
        """Predict one spectral second derivative per reconstructed band."""
        values = z.permute(0, 2, 3, 1)
        slopes = (values[..., 1:] - values[..., :-1]) / h
        rhs = F.pad(6 * (slopes[..., 1:] - slopes[..., :-1]), (1, 1))
        base = self.estimate_m(rhs)
        features = self.estimate_m1(values)
        return base + self.delt(torch.cat((base, features), dim=-1))

    def forward(self, y, input_mask=None, xdiff=None, delt_x=None):
        """Return recovered bands and local cubic coefficients.

        xdiff contains C-1 positive wavelength spacings. The legacy delt_x
        argument is accepted for callers that previously evaluated each knot.
        """
        if input_mask is None or xdiff is None:
            raise ValueError("Supply (Phi, Phi_s) and the wavelength spacings.")
        h = torch.as_tensor(xdiff, dtype=y.dtype, device=y.device)
        if h.shape != (self.dim - 1,) or not torch.isfinite(h).all() or not (h > 0).all():
            raise ValueError("Expected C-1 positive finite wavelength spacings.")
        phi, phi_s = input_mask
        width = y.shape[-1] - 2 * (self.dim - 1)
        if width != 256 or y.shape[-2] != 256:
            raise ValueError("The denoisers expect a 256 x 256 field of view.")
        phi = phi.expand(y.shape[0], -1, -1, -1)
        phi_s = phi_s.expand(y.shape[0], -1, -1)
        z, alphas, betas = self.initial_cassi(y, phi)
        z = self.z_init(z)

        # Only the discrete estimates enter the next data-fidelity update.
        for i, denoiser in enumerate(self.denoisers):
            alpha = alphas[:, i]
            beta = betas[:, i:i + 1]
            residual = (y - A(z, phi)) / (alpha + phi_s)
            x = shift_back_3d(z + At(residual, phi))
            beta_map = beta.expand(-1, -1, x.shape[-2], x.shape[-1])
            z = denoiser(torch.cat((x, beta_map), dim=1))
            if i + 1 < self.num_iterations:
                z = shift_3d(z)

        # The single final PEM and the band values both receive dense supervision.
        curvature = self.estimate_curvature(z, h)
        nodes = z[..., :width]
        coeff = m2abcd(nodes.permute(0, 2, 3, 1), curvature[:, :, :width], h)
        return nodes, coeff
