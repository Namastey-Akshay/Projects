import torch
import torch.nn as nn
import timm 

# Define model FIRST
class CropDiseaseModel(nn.Module):
    def __init__(self, num_classes=32):
        super().__init__()
        self.model = timm.create_model(
            "efficientnet_b3",
            pretrained=False,
            num_classes=num_classes
        )

    def forward(self, x):
        return self.model(x)

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = CropDiseaseModel(num_classes=32)
model.load_state_dict(
    torch.load("models/efficientnet_b3_disease_model.pth", map_location=device)
)
model.to(device)
model.eval()

print("✅ EfficientNet-B3 model loaded successfully")
