import torch
import torch.nn.functional as F
import numpy as np


def get_model_fn(model, train=False):
    input_dim = (model.module if hasattr(model, "module") else model).input_dim
    def model_fn(x, t):
        if train:
            model.train()
        else:
            model.eval()
        return model(x[...,:input_dim], t)
    return model_fn


def create_basis_vectors(vocab_size, device):
    """Create one-hot basis vectors on the positive orthant of the sphere.
    
    For token k, e_k is a unit vector with 1 at position k and 0 elsewhere.
    This corresponds to x_1 = e_y in PDF Section 5.1.
    
    Parameters
    ----------
    vocab_size : int
        Size of vocabulary.
    device : torch.device
        Device to create tensors on.
        
    Returns
    -------
    basis_vectors : torch.Tensor, shape=[vocab_size, vocab_size]
        Basis vectors on the sphere (already unit norm).
    """
    # Create identity matrix (one-hot vectors)
    basis_vectors = torch.eye(vocab_size, device=device)
    # Already unit norm, so no normalization needed
    return basis_vectors


def topk_truncation(probs, k):
    """Top-k truncation for deterministic approximation.
    
    Implements PDF Eq. (7): truncate to k most likely tokens.
    
    Parameters
    ----------
    probs : torch.Tensor, shape=[..., vocab_size]
        Probability distribution.
    k : int
        Number of top tokens to keep.
        
    Returns
    -------
    topk_probs : torch.Tensor, shape=[..., vocab_size]
        Renormalized probabilities restricted to top-k.
    topk_indices : torch.Tensor, shape=[..., k]
        Indices of top-k tokens.
    """
    # Get top-k values and indices
    topk_values, topk_indices = torch.topk(probs, k, dim=-1)
    
    # Create mask for top-k
    batch_shape = probs.shape[:-1]
    vocab_size = probs.shape[-1]
    topk_mask = torch.zeros(*batch_shape, vocab_size, device=probs.device, dtype=torch.bool)
    topk_mask.scatter_(-1, topk_indices, True)
    
    # Renormalize
    topk_probs = torch.where(topk_mask, probs, torch.zeros_like(probs))
    topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clip(min=1e-10)
    
    return topk_probs, topk_indices


def nucleus_sampling(probs, p):
    """Nucleus (top-p) sampling for Monte Carlo estimation.
    
    Implements PDF Eq. (8): choose minimal set with cumulative probability >= p.
    
    Parameters
    ----------
    probs : torch.Tensor, shape=[..., vocab_size]
        Probability distribution.
    p : float
        Nucleus threshold in (0, 1).
        
    Returns
    -------
    nucleus_probs : torch.Tensor, shape=[..., vocab_size]
        Renormalized probabilities restricted to nucleus.
    nucleus_mask : torch.Tensor, shape=[..., vocab_size]
        Boolean mask indicating which tokens are in the nucleus.
    """
    # Sort probabilities in descending order
    sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
    
    # Compute cumulative probabilities
    cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
    
    # Find nucleus: tokens with cumsum <= p (but we want the minimal set >= p)
    # Actually, we want the first index where cumsum >= p, then include all up to that
    nucleus_mask_sorted = cumsum_probs <= p
    # Always include at least the top token
    nucleus_mask_sorted[..., 0] = True
    
    # Map sorted mask back to original positions using scatter
    nucleus_mask = torch.zeros_like(probs, dtype=torch.bool)
    for i in range(vocab_size):
        # Get the original index for sorted position i
        original_idx = sorted_indices[..., i:i+1]  # [..., 1]
        is_in_nucleus = nucleus_mask_sorted[..., i:i+1]  # [..., 1]
        # Scatter back: set nucleus_mask[original_idx] = is_in_nucleus
        nucleus_mask.scatter_(-1, original_idx, is_in_nucleus)
    
    # Renormalize probabilities over nucleus
    nucleus_probs = torch.where(nucleus_mask, probs, torch.zeros_like(probs))
    nucleus_probs = nucleus_probs / nucleus_probs.sum(dim=-1, keepdim=True).clip(min=1e-10)
    
    return nucleus_probs, nucleus_mask


def compute_conditional_expectation_velocity(x_t, t, probs, sde, method='full', k=None, p=None, num_samples=1, eps=1e-6):
    """Compute deterministic velocity field via conditional expectation.
    
    Implements PDF Eq. (6): v_θ(x_t, t, c) = Σ_k p_θ(k|x_t, t, c) * 1/(1-t) * log_{x_t}(e_k)
    
    Supports three methods:
    - 'full': Exact computation (expensive for large vocab)
    - 'topk': Top-k truncation (PDF Eq. 7)
    - 'nucleus': Nucleus sampling Monte Carlo (PDF Eq. 8)
    
    Parameters
    ----------
    x_t : torch.Tensor, shape=[..., vocab_size]
        Current point on the sphere.
    t : torch.Tensor, shape=[...]
        Current time.
    probs : torch.Tensor, shape=[..., vocab_size]
        Endpoint posterior p_θ(k|x_t, t, c).
    sde : LogBridge
        SDE object with manifold.
    method : str
        'full', 'topk', or 'nucleus'.
    k : int, optional
        Number of top tokens for top-k method.
    p : float, optional
        Nucleus threshold for nucleus method.
    num_samples : int
        Number of Monte Carlo samples for nucleus method.
    eps : float
        Small value for numerical stability.
        
    Returns
    -------
    velocity : torch.Tensor, shape=[..., vocab_size]
        Deterministic velocity field in tangent space at x_t.
    """
    vocab_size = probs.shape[-1]
    device = probs.device
    batch_shape = probs.shape[:-1]
    
    # Create basis vectors e_k on the sphere
    basis_vectors = create_basis_vectors(vocab_size, device)  # [vocab_size, vocab_size]
    
    if method == 'full':
        # Exact computation: sum over all tokens
        # Expand basis_vectors to match batch dimensions
        # basis_vectors: [vocab_size, vocab_size]
        # x_t: [..., vocab_size]
        # We need to compute log_{x_t}(e_k) for each k
        
        # Reshape for broadcasting
        # x_t: [B, L, vocab_size] -> [B, L, 1, vocab_size]
        x_t_expanded = x_t.unsqueeze(-2)  # [..., 1, vocab_size]
        # basis_vectors: [vocab_size, vocab_size] -> [1, 1, vocab_size, vocab_size]
        basis_expanded = basis_vectors.unsqueeze(0).unsqueeze(0)  # [1, 1, vocab_size, vocab_size]
        
        # Compute log_{x_t}(e_k) for all k
        # We need to handle this per position
        velocity = torch.zeros_like(x_t)
        
        # Compute for each token k
        for k in range(vocab_size):
            e_k = basis_vectors[k:k+1]  # [1, vocab_size]
            # Expand e_k to match x_t shape
            e_k_expanded = e_k.expand_as(x_t)  # [..., vocab_size]
            
            # Compute log_{x_t}(e_k)
            log_vec = sde.manifold.log(point=e_k_expanded, base_point=x_t, eps=eps)  # [..., vocab_size]
            
            # Scale by 1/(1-t) and weight by probability
            one_minus_t = (1 - t).clip(min=eps)
            if len(one_minus_t.shape) < len(x_t.shape) - 1:
                one_minus_t = one_minus_t.view(*one_minus_t.shape, *([1] * (len(x_t.shape) - len(one_minus_t.shape) - 1)))
            target_vel = torch.einsum("...,...i->...i", 1.0 / one_minus_t, log_vec)
            
            # Weight by probability p_θ(k|x_t, t, c)
            prob_k = probs[..., k:k+1]  # [..., 1]
            velocity = velocity + torch.einsum("...,...i->...i", prob_k, target_vel)
    
    elif method == 'topk':
        # Top-k truncation (PDF Eq. 7)
        if k is None:
            k = min(50, vocab_size)  # Default top-50
        
        topk_probs, topk_indices = topk_truncation(probs, k)
        
        velocity = torch.zeros_like(x_t)
        
        # Only compute for top-k tokens
        for pos in range(k):
            # Get indices for this position in top-k
            k_idx = topk_indices[..., pos]  # [..., 1] or scalar per batch element
            
            # Create e_k for each sample
            # This is tricky because k_idx varies per sample
            # We'll use gather to get the basis vectors
            k_idx_flat = k_idx.flatten()
            e_k_flat = basis_vectors[k_idx_flat]  # [batch_size, vocab_size]
            e_k = e_k_flat.view(*k_idx.shape, vocab_size)  # [..., vocab_size]
            
            # Compute log_{x_t}(e_k)
            log_vec = sde.manifold.log(point=e_k, base_point=x_t, eps=eps)
            
            # Scale by 1/(1-t)
            one_minus_t = (1 - t).clip(min=eps)
            if len(one_minus_t.shape) < len(x_t.shape) - 1:
                one_minus_t = one_minus_t.view(*one_minus_t.shape, *([1] * (len(x_t.shape) - len(one_minus_t.shape) - 1)))
            target_vel = torch.einsum("...,...i->...i", 1.0 / one_minus_t, log_vec)
            
            # Weight by renormalized probability
            prob_k = topk_probs.gather(-1, k_idx.unsqueeze(-1)).squeeze(-1)  # [...]
            velocity = velocity + torch.einsum("...,...i->...i", prob_k, target_vel)
    
    elif method == 'nucleus':
        # Nucleus sampling Monte Carlo (PDF Eq. 8)
        if p is None:
            p = 0.9  # Default nucleus threshold
        
        nucleus_probs, nucleus_mask = nucleus_sampling(probs, p)
        
        # Monte Carlo estimation
        velocity = torch.zeros_like(x_t)
        
        for s in range(num_samples):
            # Sample from nucleus distribution
            # Create categorical distribution over nucleus tokens
            nucleus_probs_flat = nucleus_probs.flatten(0, -2)  # [batch*seq, vocab_size]
            nucleus_mask_flat = nucleus_mask.flatten(0, -2)  # [batch*seq, vocab_size]
            
            # Sample indices
            sampled_indices = []
            for i in range(nucleus_probs_flat.shape[0]):
                valid_probs = nucleus_probs_flat[i][nucleus_mask_flat[i]]
                valid_indices = torch.where(nucleus_mask_flat[i])[0]
                if len(valid_indices) > 0:
                    dist = torch.distributions.Categorical(probs=valid_probs)
                    sampled_idx = valid_indices[dist.sample()]
                else:
                    sampled_idx = torch.argmax(nucleus_probs_flat[i])
                sampled_indices.append(sampled_idx)
            
            sampled_indices = torch.stack(sampled_indices).view(*batch_shape)  # [...]
            
            # Get e_k for sampled indices
            sampled_indices_flat = sampled_indices.flatten()
            e_k_flat = basis_vectors[sampled_indices_flat]
            e_k = e_k_flat.view(*sampled_indices.shape, vocab_size)
            
            # Compute log_{x_t}(e_k)
            log_vec = sde.manifold.log(point=e_k, base_point=x_t, eps=eps)
            
            # Scale by 1/(1-t)
            one_minus_t = (1 - t).clip(min=eps)
            if len(one_minus_t.shape) < len(x_t.shape) - 1:
                one_minus_t = one_minus_t.view(*one_minus_t.shape, *([1] * (len(x_t.shape) - len(one_minus_t.shape) - 1)))
            target_vel = torch.einsum("...,...i->...i", 1.0 / one_minus_t, log_vec)
            
            # Average over samples (unbiased estimator)
            velocity = velocity + target_vel / num_samples
    
    else:
        raise ValueError(f"Unknown method: {method}. Must be 'full', 'topk', or 'nucleus'.")
    
    return velocity


def get_drift_fn(model, sde, train=False, sampling=False, **kwargs):
    """Get drift function for probability flow ODE.
    
    Implements PDF Section 5: Probabilistic Endpoint Flow Matching (PEFM).
    The model learns endpoint posterior p_θ(k|x_t, t, c) via cross-entropy,
    and we compute deterministic velocity via conditional expectation (PDF Eq. 6).
    """
    if sampling:
        assert not train, "Must sample in eval mode"
    model_fn = get_model_fn(model, train=train)
    
    # Get approximation method from kwargs
    method = kwargs.get('velocity_method', 'topk')  # 'full', 'topk', or 'nucleus'
    topk_k = kwargs.get('topk_k', 50)
    nucleus_p = kwargs.get('nucleus_p', 0.9)
    nucleus_samples = kwargs.get('nucleus_samples', 1)

    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        def drift_fn(x, t):
            # Get endpoint posterior p_θ(k|x_t, t, c)
            logits = model_fn(x, t).to(torch.float32)  # [..., vocab_size]
            
            # Handle case where model output vocab_size < x.shape[-1]
            if logits.shape[-1] < x.shape[-1]:
                # Pad with zeros for mask token or extra dimensions
                padding = torch.zeros((*logits.shape[:-1], x.shape[-1] - logits.shape[-1]), 
                                     device=logits.device)
                logits = torch.cat([logits, padding], dim=-1)
            
            probs = F.softmax(logits, dim=-1)  # [..., vocab_size]
            
            # Compute deterministic velocity via conditional expectation (PDF Eq. 6)
            velocity = compute_conditional_expectation_velocity(
                x_t=x, 
                t=t, 
                probs=probs, 
                sde=sde,
                method=method,
                k=topk_k,
                p=nucleus_p,
                num_samples=nucleus_samples
            )
            
            # Scale by drift coefficient and project to tangent space
            drift = sde.scale_by_coeff(velocity, t)
            drift = sde.manifold.to_tangent(drift, x)
            
            return drift

    return drift_fn