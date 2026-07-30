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

vgg = vgg19(weights="DEFAULT").features.to(device).eval()
for p in vgg.parameters():
    p.requires_grad_(False)

# VGG was trained on ImageNet-normalized images -- without this, the
# features it extracts are meaningfully different from what it expects.
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)


def normalize(img):
    return (img - mean) / std


# Standard Gatys et al. layer choices (indices into vgg19.features)
content_layer = "21"                        # conv4_2
style_layers = ["0", "5", "10", "19", "28"]  # conv1_1, conv2_1, conv3_1, conv4_1, conv5_1


def get_features(img, model):
    features = {}
    x = normalize(img)
    for name, layer in model._modules.items():
        x = layer(x)
        if name == content_layer or name in style_layers:
            features[name] = x
    return features


def gram_matrix(x):
    # Captures texture/style statistics independent of spatial position --
    # this is the key ingredient your original code was missing.
    b, c, h, w = x.size()
    x = x.view(c, h * w)
    return x @ x.t() / (c * h * w)


content_features = get_features(content, vgg)
style_features = get_features(style, vgg)
style_grams = {layer: gram_matrix(style_features[layer]) for layer in style_layers}

optimizer = optim.Adam([generated], lr=0.01)

content_weight = 1
style_weight = 1e6  # style loss needs to dominate much more than 0.01x

print("Starting Neural Style Transfer...")

for step in range(300):

    optimizer.zero_grad()

    gen_features = get_features(generated, vgg)

    content_loss = torch.mean(
        (gen_features[content_layer] - content_features[content_layer]) ** 2
    )

    style_loss = 0
    for layer in style_layers:
        gen_gram = gram_matrix(gen_features[layer])
        style_loss = style_loss + torch.mean((gen_gram - style_grams[layer]) ** 2)

    total_loss = content_weight * content_loss + style_weight * style_loss

    total_loss.backward()
    optimizer.step()

    if step % 50 == 0:
        print(
            f"Step {step} "
            f"Total: {total_loss.item():.4f} "
            f"Content: {content_loss.item():.4f} "
            f"Style: {style_loss.item():.6f}"
        )

output = generated.squeeze().cpu().detach().clamp(0, 1)

transforms.ToPILImage()(output).save("output.jpg")

print("Output saved as output.jpg")