import torch
from model import FloodCNN

model = FloodCNN()
model.load_state_dict(torch.load("flood.pt"))
model.eval()

dummy = torch.randn(1,1,256,256)

torch.onnx.export(
    model,
    dummy,
    "../models/flood_model/1/model.onnx",
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0:"batch"}, "output":{0:"batch"}},
    opset_version=11
)
