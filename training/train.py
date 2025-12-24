import torch
from model import FloodCNN

model = FloodCNN()
optimizer = torch.optim.Adam(model.parameters(), 1e-3)
loss_fn = torch.nn.BCELoss()

# dummy training loop (replace with real flood data)
for _ in range(10):
    x = torch.rand(4, 1, 256, 256)
    y = torch.rand(4, 1)
    pred = model(x)
    loss = loss_fn(pred, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

torch.save(model.state_dict(), "flood.pt")
