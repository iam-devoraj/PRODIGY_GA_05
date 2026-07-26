import torch
import torch.optim as optim

from PIL import Image
import torchvision.transforms as transforms
from torchvision.models import vgg19

device = "cuda" if torch.cuda.is_available() else "cpu"

image_size = 256

loader = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor()
])


def load_image(path):
    image = Image.open(path).convert("RGB")
    image = loader(image).unsqueeze(0)
    return image.to(device)

content = load_image("content.jpg.png")
style = load_image("style.jpg.png")

generated = content.clone().requires_grad_(True)

model = vgg19(weights="DEFAULT").features.to(device).eval()

optimizer = optim.Adam([generated], lr=0.01)

print("Starting Neural Style Transfer...")

for step in range(300):

    optimizer.zero_grad()

    gen_features = model(generated)
    content_features = model(content)
    style_features = model(style)

    content_loss = torch.mean(
        (gen_features - content_features) ** 2
    )

    style_loss = torch.mean(
        (gen_features - style_features) ** 2
    )

    total_loss = content_loss + 0.01 * style_loss

    total_loss.backward()

    optimizer.step()

    if step % 50 == 0:
        print(
            f"Step {step} "
            f"Loss: {total_loss.item():.4f}"
        )

output = generated.squeeze().cpu().detach()

transforms.ToPILImage()(output).save(
    "output.jpg"
)

print("Output saved as output.jpg")