import torch
import torch.nn as nn

class Dummy(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(256, 1)

    def forward(self, x):
        return self.fc(x)

model = Dummy()
model.eval()

dummy_input = torch.randn(1, 256)

torch.onnx.export(
    model,
    dummy_input,
    "../models/flood_model/1/model.onnx",
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={
        "input": {0: "batch_size"},
        "output": {0: "batch_size"}
    },
    opset_version=11
)

print("✅ Dynamic-batch model.onnx created")
