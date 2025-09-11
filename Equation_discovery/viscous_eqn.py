import torch
import torch.nn as nn
from torch.optim import Adam
import numpy as np
from synthetic_data import burger_data, get_colloc_points
import os

class Burger_FCN(nn.Module):
  def __init__(self, in_dim=2, out_dim=1, num_layers=3, hidden=64):
    super().__init__()
    layers = [nn.Linear(in_dim, hidden), nn.Tanh()]
    for _ in range(num_layers):
      layers += [nn.Linear(hidden, hidden), nn.Tanh()]
    layers.append(nn.Linear(hidden, out_dim))
    self.net = nn.Sequential(*layers)

  def forward(self, x):
    return self.net(x)


class EquationDiscoveryTrainer:
  def __init__(self, lr=1e-3, device=None, checkpoint_path='viscous_param.pth'):
    self.fi = ['u', 'u_2', 'u_x', 'u_xx', 'uu_x']
    self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if device is None else device
    self.checkpoint_path = checkpoint_path

    # Alphas initialized on the correct device
    self.Alphas = nn.Parameter(torch.zeros(len(self.fi), device=self.device))

    # model
    self.model = Burger_FCN().to(self.device)

    # optimizer — give Alphas a smaller lr by default
    self.base_lr = lr
    self.optimizer = Adam([
      {'params': self.model.parameters(), 'lr': self.base_lr},
      {'params': [self.Alphas], 'lr': max(self.base_lr * 0.1, 1e-8)}
    ])

    self.mse_loss = nn.MSELoss()

    # data placeholder (will be set by user or by default data generator)
    self.data = None

  def to_tensor(self, arr):
    t = torch.tensor(arr, dtype=torch.float32, device=self.device)
    return t

  def residual_pde(self, xt, model=None):
    model = self.model if model is None else model
    xt = xt.clone().detach().requires_grad_(True)

    u = model(xt)  # shape (N,1)
    # gradients wrt xt
    u_grad = torch.autograd.grad(u, xt, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_x = u_grad[:, 0:1]
    u_t = u_grad[:, 1:2]

    u_xx = torch.autograd.grad(u_x, xt, grad_outputs=torch.ones_like(u_x), create_graph=True)[0][:, 0:1]
    uu_x = u * u_x
    u_sq = u ** 2

    lst = torch.cat([u, u_sq, u_x, u_xx, uu_x], dim=1)  # (N,5)

    Alphas = self.Alphas  
    fi_dot_alpha = torch.matmul(lst, Alphas.unsqueeze(1))  # (N,1)
    residual = u_t - fi_dot_alpha
    return residual

  def save_checkpoint(self, path=None):
    path = self.checkpoint_path if path is None else path
    torch.save({
        'model_state_dict': self.model.state_dict(),
        'alphas': self.Alphas.detach().cpu(),
        'optimizer_state_dict': self.optimizer.state_dict()
    }, path)

  def load_checkpoint(self, path=None):
    path = self.checkpoint_path if path is None else path
    if not os.path.exists(path):
      return False
    checkpoint = torch.load(path, map_location=self.device)
    self.model.load_state_dict(checkpoint['model_state_dict'])

    if 'alphas' in checkpoint:
      saved_alphas = checkpoint['alphas'].to(self.device)
      if torch.isnan(saved_alphas).any():
        print('Saved alphas are NaN — reinitializing to zero')
        self.Alphas = nn.Parameter(torch.zeros(len(self.fi), device=self.device))
      else:
        self.Alphas = nn.Parameter(saved_alphas)
    else:
      self.Alphas = nn.Parameter(torch.zeros(len(self.fi), device=self.device))

    # recreate optimizer to include the (possibly new) Alphas parameter object
    self.optimizer = Adam([
      {'params': self.model.parameters(), 'lr': self.base_lr},
      {'params': [self.Alphas], 'lr': max(self.base_lr * 0.1, 1e-8)}
    ])

    if 'optimizer_state_dict' in checkpoint:
      try:
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
      except Exception:
        # optimizer state may be incompatible across versions or parameter objects
        pass
    return True

  def validate_data(self):
    if self.data is None:
      raise RuntimeError('No training data assigned to trainer. Set trainer.data = burger_data(...)')
    if not np.all(np.isfinite(self.data)):
      raise RuntimeError('self.data contains non-finite values')

  def train_nn(self, iters=2000, xt=None, u=None, colloc_pts=None, debug=False):
    # If no explicit data passed, expect trainer.data
    if xt is None or u is None:
      if self.data is None:
          self.data = burger_data(M=3000)
      xt_np = self.data[:, 0:2].astype(np.float32)
      u_np = self.data[:, 2].astype(np.float32)
    else:
      xt_np = xt
      u_np = u

    # collocation points
    if colloc_pts is None:
      colloc_pts = get_colloc_points(NC=8000)

    # quick checks
    if not np.all(np.isfinite(xt_np)) or not np.all(np.isfinite(u_np)):
      raise RuntimeError('Training data contains non-finite values')
    if not np.all(np.isfinite(colloc_pts)):
      raise RuntimeError('Collocation points contain non-finite values')

    xt_t = self.to_tensor(xt_np)
    u_t = self.to_tensor(u_np)
    if u_t.ndim == 1:
      u_t = u_t.unsqueeze(1)
    colloc_t = self.to_tensor(colloc_pts)

    # debug helpers
    torch.autograd.set_detect_anomaly(debug)

    # regularization weights and loss weights (tune as needed)
    w_data, w_pde = 1.0, 1.0
    lambda_lasso, lambda_ridge, lambda_theta = 1e-3, 1e-3, 1e-6

    # ensure optimizer references the current Alphas object
    self.optimizer = Adam([
      {'params': self.model.parameters(), 'lr': self.base_lr},
      {'params': [self.Alphas], 'lr': max(self.base_lr * 0.1, 1e-8)}
    ])

    for i in range(iters):
      self.optimizer.zero_grad()

      residual = self.residual_pde(colloc_t)
      if torch.isnan(residual).any() or torch.isinf(residual).any():
        print('NaN/Inf in residual — aborting')
        raise RuntimeError('NaN/Inf in PDE residual')
      loss_pde = torch.mean(residual ** 2)

      u_pred = self.model(xt_t)
      if torch.isnan(u_pred).any() or torch.isinf(u_pred).any():
        print('NaN/Inf in model prediction — aborting')
        raise RuntimeError('NaN/Inf in model predictions')

      loss_data = self.mse_loss(u_pred, u_t)

      lasso_penalty = lambda_lasso * torch.sum(torch.abs(self.Alphas))
      ridge_penalty = lambda_ridge * torch.sum(self.Alphas ** 2)
      theta_penalty = lambda_theta * sum(torch.sum(p ** 2) for p in self.model.parameters())

      loss_reg = lasso_penalty + ridge_penalty + theta_penalty
      total_loss = w_data * loss_data + w_pde * loss_pde + loss_reg

      total_loss.backward()

      # clip grads (safeguard)
      torch.nn.utils.clip_grad_norm_(list(self.model.parameters()) + [self.Alphas], max_norm=1.0)

      self.optimizer.step()

      # check alpha stability
      if torch.isnan(self.Alphas).any() or torch.isinf(self.Alphas).any():
        raise RuntimeError('Alphas went non-finite during training — reduce lr or reinit')

      if (i + 1) % 50 == 0 or debug:
        print(f"step {i+1:5d} | total_loss {total_loss.item():.6e} | data_loss {loss_data.item():.6e} | pde_loss {loss_pde.item():.6e} | max|alpha| {self.Alphas.abs().max().item():.6e}")
        # save checkpoint occasionally
        try:
          self.save_checkpoint()
        except Exception:
          pass

  # small helper to inspect current fitted Alphas
  def get_alphas(self):
    return self.Alphas.detach().cpu().numpy()



if __name__ == '__main__':
  # quick test: generate small dataset and run a few training steps
  print('Generating synthetic data (this may take a few seconds)...')
  data = burger_data(M=2000, nx=200, nt=None, T=0.5, L=1.0, nu=0.01, noisy=True)
  print('Data generated:', data.shape)

  trainer = EquationDiscoveryTrainer(lr=1e-3)
  trainer.data = data

  # remove any bad saved checkpoint left from previous runs (optional)
  if os.path.exists(trainer.checkpoint_path):
    try:
      os.remove(trainer.checkpoint_path)
    except Exception:
      pass

  # attempt to load checkpoint (will reinit if NaN found)
  loaded = trainer.load_checkpoint(path = 'viscous_param.pth')
  if loaded:
    print('Loaded checkpoint — continuing')
  else:
    print('No checkpoint found — starting fresh')

  # run a short debug training session
  trainer.train_nn(iters=5000, debug=True)

  print('Final alphas:', trainer.get_alphas())
  print('Done.')
