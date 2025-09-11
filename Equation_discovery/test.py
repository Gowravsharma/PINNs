import torch
import torch.nn as nn
import numpy as np
import Equation_discovery.synthetic_data as syndata
from torch.optim import Adam
import os

class Burger_FCN(nn.Module):
  def __init__(self, in_dim = 2, out_dim = 1,num_layers = 3, Hidden = 64):
    super().__init__()
    layers = []
    layers.append(nn.Linear(in_dim, Hidden))
    layers.append(nn.Tanh())
    for i in range(num_layers):
      layers.append(nn.Linear(Hidden, Hidden))
      layers.append(nn.Tanh())
    layers.append(nn.Linear(Hidden, out_dim))
    self.net = nn.Sequential(*layers)

  def forward(self, x):
    return self.net(x)

class Train:
  def __init__(self, LR = 1e-3):
    self.fi = ['u', 'u_2', 'u_x', 'u_xx', 'uu_x'] # u_t = fi . ALPHA
    self.Device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # create Alphas as a leaf nn.Parameter already on the correct device
    self.Alphas = nn.Parameter(torch.zeros(len(self.fi)))
    print('Alpha ', self.Alphas)
    self.LR = LR
    self.data = syndata.burger_data()
    self.model = Burger_FCN().to(self.Device)
    self.optimizer = Adam(self.model.parameters(), lr = self.LR)
    self.mse_loss = nn.MSELoss()
  
  def to_tensor(self, arr):
    return torch.tensor(arr, dtype= torch.float32, device = self.Device)
  
  def residual_pde(self, xt,model = None):
    model = self.model if model is None else model
    # residual = u_t - fi . Alpha
    xt.requires_grad_(True)
    u = model(xt)
    u_grad = torch.autograd.grad(u, xt, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_x = u_grad[:, 0:1]
    u_t = u_grad[:, 1:2]
    u_xx = torch.autograd.grad(u_x, xt, grad_outputs=torch.ones_like(u_x), create_graph=True)[0][:, 0:1]
    uu_x = u * u_x
    u_sq = u ** 2
    lst = [u, u_sq, u_x, u_xx, uu_x]
    lst = torch.cat(lst, dim=1)  # shape: [N, 5]
    # use the Parameter directly (it's already on the device); calling .to() would return a non-leaf Tensor
    Alphas = self.Alphas
    fi_dot_alpha = torch.matmul(lst, Alphas.unsqueeze(1))  # shape: [N, 1]
    residual = u_t - fi_dot_alpha
    return residual

  def save_checkpoint(self,path = 'viscous_param.pth'):
    torch.save({
      'model_state_dict': self.model.state_dict(),
      'alphas': self.Alphas.detach().cpu(),
      'optimizer_state_dict': self.optimizer.state_dict()
    }, path)

  def load_checkpoint(self, path = 'viscous_param.pth'):
    if not os.path.exists(path):
      return False
    checkpoint = torch.load(path, map_location = self.Device, weights_only= True)
    self.model.load_state_dict(checkpoint['model_state_dict'])
    if torch.isnan(checkpoint['alphas']).any():
      print("Saved alphas are NaN — reinitializing to zero")
      self.Alphas = nn.Parameter(torch.zeros(len(self.fi), device=self.Device))
    else:
      self.Alphas = nn.Parameter(checkpoint['alphas'].to(self.Device))

    #print('Alpha ', self.Alphas.item())
    # re-create optimizer including Alphas
    self.optimizer = Adam(list(self.model.parameters()) + [self.Alphas], lr = self.LR)
    if 'optimizer_state_dict' in checkpoint:
      try:
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
      except Exception:
        # optimizer state may be incompatible across PyTorch versions or parameter objects
        pass
    return True

  def train_nn(self, iters = 2000 ,xt = None, u = None):
    print('insode train function')
    xt = self.data[:,0:2] if xt is None else xt # N X 2
    u = self.data[:,2] if u is None else u
    xt = self.to_tensor(xt)
    u = self.to_tensor(u)
    if u.ndim == 1:   # for numpy-like
      u = u.unsqueeze(1)


    x_colloc_in = syndata.get_colloc_points() # Uniform [x,t] M X 2  use for finding residual loss
    x_colloc_in = self.to_tensor(x_colloc_in)
    
    w0, w1= (1.0,1.0)
    lambda1 , lambda2, lambda_theta = (1e-3, 1e-3, 1e-3)
    print('optimizer done')
    # ensure optimizer contains Alphas
    self.optimizer = Adam(list(self.model.parameters()) + [self.Alphas], lr = self.LR)
    print('alpha ', self.Alphas.abs().max().item())
    for i in range(iters):
      self.optimizer.zero_grad()
      
      residual = self.residual_pde(x_colloc_in)
      loss_pde = torch.mean(residual**2)

      u_pred = self.model(xt)
      loss_data = self.mse_loss(u_pred, u)

      lasso_penalty = lambda1 * torch.sum(torch.abs(self.Alphas))
      ridge_penalty = lambda2 * torch.sum(self.Alphas**2)
      overfit_penalty = lambda_theta * sum(torch.sum(p**2) for p in self.model.parameters())

      loss_regul = lasso_penalty + ridge_penalty + overfit_penalty

      total_loss = w0 * loss_data + w1 * loss_pde + loss_regul

      total_loss.backward()
     # torch.nn.utils.clip_grad_norm_(self.Alphas, max_norm=1.0)
      torch.nn.utils.clip_grad_norm_(list(self.model.parameters()) + [self.Alphas], max_norm=1.0)

      self.optimizer.step()
      if (i + 1) % 50 == 0:
        # save less frequently
        try:
          self.save_checkpoint()
        except Exception:
          pass
      #print(f'epoch {i} : Loss {total_loss.item():.6f}')
      print("step", i, "loss", total_loss.item(), "alpha max", self.Alphas.abs().max().item())



if __name__ == "__main__":
  trainer = Train(LR=1e-8)
  # attempt to load existing checkpoint if present
  loaded = trainer.load_checkpoint()
  if loaded:
    print('Loaded checkpoint, continuing training from saved state.')
  else:
    print('No checkpoint found, starting training from scratch.')
  trainer.train_nn(iters=20)


