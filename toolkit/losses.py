import torch
import torch.nn.functional as F

# --------------------
# Utils: gaussian kernel conv
# --------------------
def gaussian_kernel1d(sigma, radius=None, device='cpu', dtype=torch.float32):
    """Create 1D Gaussian kernel."""
    if radius is None:
        radius = int(4 * sigma + 0.5)
    x = torch.arange(-radius, radius+1, device=device, dtype=dtype)
    k = torch.exp(-(x**2) / (2 * sigma*sigma))
    k = k / k.sum()
    return k

def gaussian_blur(img, sigma):
    """Apply Gaussian blur to image using separable 1D convolutions."""
    # Support both [C,H,W] and [B,C,H,W] formats
    if len(img.shape) == 3:
        C,H,W = img.shape
        img = img.unsqueeze(0)  # Add batch dimension
        B = 1
    else:
        B,C,H,W = img.shape
    
    device = img.device
    dtype = img.dtype
    k1 = gaussian_kernel1d(sigma, device=device, dtype=dtype)
    k1 = k1.view(1,1,1,-1)  # horizontal
    pad = k1.shape[-1]//2
    out = F.pad(img, (pad,pad,0,0), mode='reflect')
    out = F.conv2d(out, k1.repeat(C,1,1,1), groups=C)
    # vertical
    k2 = k1.transpose(-1,-2)
    out = F.pad(out, (0,0,pad,pad), mode='reflect')
    out = F.conv2d(out, k2.repeat(C,1,1,1), groups=C)
    
    # Remove batch dimension if input was 3D
    if len(img.shape) == 4 and B == 1:
        out = out.squeeze(0)
    return out

# --------------------
# Low-frequency L2/L1 Loss
# --------------------
def lowfreq_loss(render, gt, sigma=4.0, mode='l1'):
    """Low frequency loss after Gaussian blur."""
    r_blur = gaussian_blur(render, sigma)
    t_blur = gaussian_blur(gt, sigma)
    if mode == 'l1':
        return F.l1_loss(r_blur, t_blur)
    else:  # l2/mse
        return F.mse_loss(r_blur, t_blur)

def multi_scale_lowfreq_loss(render, gt, sigmas=[2.0, 4.0, 8.0], mode='l1'):
    """Multi-scale low frequency loss."""
    loss = 0
    for sigma in sigmas:
        loss += lowfreq_loss(render, gt, sigma=sigma, mode=mode)
    return loss / len(sigmas)

# --------------------
# Soft Histogram Loss
# --------------------
def soft_histogram(x, nbins=64, value_range=(0.0,1.0), sigma_bin=0.01):
    """Compute differentiable histogram using soft assignments."""
    # Support both [C,H,W] and [B,C,H,W] formats
    if len(x.shape) == 3:
        C,H,W = x.shape
        x = x.unsqueeze(0)  # Add batch dimension
        B = 1
    else:
        B,C,H,W = x.shape
    
    x_flat = x.view(B,C,-1)  # [B,C,N]
    bins = torch.linspace(value_range[0], value_range[1], nbins, device=x.device, dtype=x.dtype)
    bins = bins.view(1,1,nbins)  # [1,1,nb]
    # compute soft assignment: gaussian of (x - bin)
    x_exp = x_flat.unsqueeze(-1)  # [B,C,N,1]
    diff = x_exp - bins  # [B,C,N,nb]
    w = torch.exp(-(diff**2) / (2 * sigma_bin**2))  # [B,C,N,nb]
    hist = w.sum(dim=2)  # sum over pixels: [B,C,nb]
    hist = hist / (hist.sum(dim=-1, keepdim=True) + 1e-8)  # normalize -> distribution
    
    # Remove batch dimension if input was 3D
    if len(x.shape) == 4 and B == 1:
        hist = hist.squeeze(0)
    return hist  # [B,C,nb] or [C,nb]

def hist_loss(render, gt, nbins=64, sigma_bin=0.02, mode='l2'):
    """Compare histograms using L2 or KL divergence."""
    hr = soft_histogram(render, nbins=nbins, sigma_bin=sigma_bin)
    ht = soft_histogram(gt, nbins=nbins, sigma_bin=sigma_bin)
    if mode == 'l2':
        return ((hr - ht)**2).mean()
    else:  # kl
        eps = 1e-8
        return (ht * torch.log((ht + eps)/(hr + eps))).mean()

# --------------------
# Feature Distribution Loss
# --------------------
def sliced_wasserstein_loss(fx, fy, nproj=64):
    """Compute sliced Wasserstein distance between feature distributions."""
    # fx,fy: [B, D, N] (D feature dim, N patches/pixels)
    B,D,N = fx.shape
    # sample random projections
    proj = torch.randn(D, nproj, device=fx.device, dtype=fx.dtype)  # [D, nproj]
    proj = proj / (proj.norm(dim=0, keepdim=True) + 1e-8)
    # project: [B, nproj, N]
    px = torch.einsum('bdn,dq->bqn', fx, proj)
    py = torch.einsum('bdn,dq->bqn', fy, proj)
    # sort along N
    sx, _ = px.sort(dim=2)
    sy, _ = py.sort(dim=2)
    return F.l1_loss(sx, sy)

def feature_distribution_loss(render, gt, patch_size=16, nproj=64):
    """Feature distribution loss using RGB patches."""
    # Support both [C,H,W] and [B,C,H,W] formats
    if len(render.shape) == 3:
        render = render.unsqueeze(0)
        gt = gt.unsqueeze(0)
    
    # Downsample to patches
    r_down = F.adaptive_avg_pool2d(render, (patch_size, patch_size))
    t_down = F.adaptive_avg_pool2d(gt, (patch_size, patch_size))
    # Reshape to [B, C, N]
    r_feat = r_down.view(r_down.shape[0], r_down.shape[1], -1)
    t_feat = t_down.view(t_down.shape[0], t_down.shape[1], -1)
    
    loss = sliced_wasserstein_loss(r_feat, t_feat, nproj=nproj)
    
    # Remove batch dimension if input was 3D
    if len(render.shape) == 4 and render.shape[0] == 1:
        loss = loss.squeeze(0) if isinstance(loss, torch.Tensor) and len(loss.shape) > 0 else loss
    return loss

# --------------------
# SSIM Loss
# --------------------
def ssim_loss(render, gt, window_size=11, sigma=1.5):
    """Compute SSIM loss."""
    # Support both [C,H,W] and [B,C,H,W] formats
    if len(render.shape) == 3:
        render = render.unsqueeze(0)
        gt = gt.unsqueeze(0)
    
    C = render.shape[1]  # number of channels
    
    # Create Gaussian window
    window = gaussian_kernel1d(sigma, radius=window_size//2)
    window = window.unsqueeze(0) * window.unsqueeze(1)  # 2D window
    window = window.view(1,1,window_size,window_size)
    window = window.to(render.device, render.dtype)
    window = window / window.sum()
    
    # Expand window to match the number of channels
    window = window.repeat(C,1,1,1)

    # Compute means (without groups)
    mu1 = F.conv2d(render, window, padding=window_size//2, groups=C)
    mu2 = F.conv2d(gt, window, padding=window_size//2, groups=C)
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1*mu2

    # Compute variances and covariance
    sigma1_sq = F.conv2d(render**2, window, padding=window_size//2, groups=C) - mu1_sq
    sigma2_sq = F.conv2d(gt**2, window, padding=window_size//2, groups=C) - mu2_sq
    sigma12 = F.conv2d(render*gt, window, padding=window_size//2, groups=C) - mu1_mu2

    # SSIM constants
    C1 = 0.01**2
    C2 = 0.03**2

    # Compute SSIM
    ssim = ((2*mu1_mu2 + C1)*(2*sigma12 + C2)) / ((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))
    loss = 1 - ssim.mean()
    
    # Remove batch dimension if input was 3D
    if len(render.shape) == 4 and render.shape[0] == 1:
        loss = loss.squeeze(0) if isinstance(loss, torch.Tensor) and len(loss.shape) > 0 else loss
    return loss

def multi_scale_ssim_loss(render, gt, num_scales=3):
    """Multi-scale SSIM loss."""
    loss = 0
    cur_render, cur_gt = render, gt
    for i in range(num_scales):
        loss += ssim_loss(cur_render, cur_gt)
        if i < num_scales-1:
            cur_render = F.avg_pool2d(cur_render, 2)
            cur_gt = F.avg_pool2d(cur_gt, 2)
    return loss / num_scales

# --------------------
# Combined Loss
# --------------------
def combined_loss(render, gt, lambda_blur=1.0, lambda_hist=0.5, 
                 lambda_swd=0.5, lambda_ssim=0.3, verbose=True):
    """Combined loss function using multiple components for a single view."""
    view_losses = {}
    
    # Multi-scale low frequency loss
    blur_loss = multi_scale_lowfreq_loss(render, gt, sigmas=[2.0, 4.0, 8.0])
    view_losses['blur'] = lambda_blur * blur_loss
    
    # Histogram matching
    hist_loss_val = hist_loss(render, gt, nbins=32, sigma_bin=0.03)
    view_losses['hist'] = lambda_hist * hist_loss_val
    
    # Feature distribution matching
    swd_loss = feature_distribution_loss(render, gt, patch_size=16, nproj=64)
    view_losses['swd'] = lambda_swd * swd_loss
    
    # Multi-scale SSIM (optional, as it might be too strict for smoke)
    if lambda_ssim > 0:
        ssim_loss_val = multi_scale_ssim_loss(render, gt, num_scales=3)
        view_losses['ssim'] = lambda_ssim * ssim_loss_val
    
    total_loss = sum(view_losses.values())
    
    if verbose:
        print(f"\nLoss Components:")
        print(f"  Low-freq Loss (λ={lambda_blur}): {view_losses['blur']:.6f}")
        print(f"  Hist Loss (λ={lambda_hist}): {view_losses['hist']:.6f}")
        print(f"  SWD Loss (λ={lambda_swd}): {view_losses['swd']:.6f}")
        if lambda_ssim > 0:
            print(f"  SSIM Loss (λ={lambda_ssim}): {view_losses['ssim']:.6f}")
        print(f"Total Loss: {total_loss:.6f}")
        print("-" * 50)
    
    return total_loss
