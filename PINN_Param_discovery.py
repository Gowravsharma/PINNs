import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

torch.manual_seed(0)
np.random.seed(0)
Device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class PINN(nn.Module):
  def __init__(self, in_dim = 2, out_dim = 1, hidden = 64, n_layers = 4):
    super().__init__()
    layers = []
    layers.append(nn.Linear(in_dim, hidden))
    layers.append(nn.Tanh())
    for _ in range(n_layers - 1):
      layers.append(nn.Linear(hidden, hidden))
      layers.append(nn.Tanh())
    layers.append(nn.Linear(hidden, out_dim))
    self.net = nn.Sequential(*layers)
     
    # learnable log viscousity , nu > 0 
    self.log_nu = nn.parameter(torch.tersor(np.log(1e-2), dtype = torch.float32))

  def forward(self, x):
    return self.net(x)
  
  def nu(self):
    return torch.nn.functional.softplus(self.log_nu) + 1e-8
  
def pde_residual(model, xyt):
  # xyt [x,t]
  xyt = xyt.clone().detach().require_grad_(True)
  u = model(xyt)

  grad_u =  torch.autograd.grad(u, xyt, grad_outputs = torch.ones_like(u), create_graph= True)[0]
  u_x = grad_u[:, 0:1] # used slicing to keep the dimension i.e 2D
  u_t = grad_u[:, 1:2]
  u_xx = torch.autograd.grad(u_x, xyt, grad_outputs = torch.ones_like(u_x), create_graph= True)[0]
  nu = model.nu()
  # byrgers' residual: u_t + u * u_x - nu * u_xx
  residual =  u_t + u * u_x - nu * u_xx
  return residual

def to_input_tensor(arr):
  return torch.tensor(arr, dtype= torch.float32, device = Device)

def train(x_data, y_data, X_colloc_t, num_iters = 8000, model = PINN().to(Device), print_every = 20):
  optimizer = optim.Adam(model.parameters(), lr = 1e-3)
  mse_loss = nn.MSELOSS()

  # loss Weights
  w_data = 1.0
  w_pde = 1.0

  x_data_in = x_data
  X_colloc_in = X_colloc_t

  for epoch in range(1, num_iters):
    model.train()
    optimizer.zero_grad()

    pred_u = model(x_data_in)
    loss_data = mse_loss(pred_u, y_data)
    #PDE loss
    res = pde_residual(model, X_colloc_in)
    loss_pde = torch.mean(res**2)
    loss = w_data * loss_data + w_pde * loss_pde
    loss.backward()
    optimizer.step()
    if epoch % print_every == 0 or epoch == 1:
      with torch.no_grad():
        print(f"Epoch {epoch:5d} | Total loss {loss.item():.3e} | data {loss_data.item():.3e} | pde {loss_pde.item():.3e} | nu {model.nu().item():.5f}")


