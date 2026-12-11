######################
#    MSL Inference   #
#    DAE-DeepLab     #
#    KJB Dec 2026    #
######################
import csv
from pathlib import Path
import joblib
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50

CLASSES = [
    "BorderPixels", "PolygonRidge", "AeolianCover", "MottledGround",
    "Road", "ErodedRidgesAndTumuli", "Tumulus", "Objects",
    "PatternedGround", "DrainageChannelRidge", "MudCrack", "SaltPan"]
NUM_CLASSES = len(CLASSES)

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "deeplearning"
MSL_DIR = DATA_DIR / "msl-images"
MODEL_PATH = PROJECT_DIR / "best_dae_deeplab_bs16_lr1e-4_noaug.pt"
OUTPUT_DIR = PROJECT_DIR / "msl_predictions" / "dae_deeplab_test"
MASK_DIR = OUTPUT_DIR / "masks"
COLOR_DIR = OUTPUT_DIR / "colored_masks"
OVERLAY_DIR = OUTPUT_DIR / "overlays"

for folder in [MASK_DIR, COLOR_DIR, OVERLAY_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
COLORS = np.array([
    [230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48], [145, 30, 180],
    [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212], [0, 128, 128], [220, 190, 255]
], dtype=np.uint8)

def to_unit_rgb(x):
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return torch.clamp(x * std + mean, 0.0, 1.0)

def from_unit_rgb(x):
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (x - mean) / std

class ResNetFeatureEncoder(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        network = resnet50(weights=None)
        self.stem = nn.Sequential(network.conv1, network.bn1, network.relu, network.maxpool)
        self.layer1 = network.layer1
        self.layer2 = network.layer2
        self.layer3 = network.layer3
        self.layer4 = network.layer4
    def forward(self, x):
        low = self.layer1(self.stem(x))
        high = self.layer4(self.layer3(self.layer2(low)))
        return low, high

class ASPP(nn.Module):
    def __init__(self, in_channels=2048, out_channels=256):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),)])
        for dilation in (6, 12, 18):
            self.branches.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_channels, out_channels, kernel_size=3,
                        padding=dilation, dilation=dilation, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),))
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),)
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * 5, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.5),)

    def forward(self, x):
        size = x.shape[-2:]
        outputs = [branch(x) for branch in self.branches]
        pooled = F.interpolate(self.global_pool(x), size=size, mode="bilinear", align_corners=False)
        outputs.append(pooled)
        return self.project(torch.cat(outputs, dim=1))

class DeepLabV3PlusHead(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.aspp = ASPP(2048, 256)
        self.low_project = nn.Sequential(
            nn.Conv2d(256, 48, kernel_size=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),)
        self.decoder = nn.Sequential(
            nn.Conv2d(304, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.5),)
        self.classifier = nn.Conv2d(256, num_classes, kernel_size=1)
    def forward(self, low, high, output_size):
        x = F.interpolate(self.aspp(high), size=low.shape[-2:], mode="bilinear", align_corners=False)
        x = self.decoder(torch.cat([x, self.low_project(low)], dim=1))
        return F.interpolate(self.classifier(x), size=output_size, mode="bilinear", align_corners=False)

class DeepLabV3Plus(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, pretrained=False):
        super().__init__()
        self.encoder = ResNetFeatureEncoder(pretrained=pretrained)
        self.head = DeepLabV3PlusHead(num_classes)
    def forward(self, x):
        low, high = self.encoder(x)
        return self.head(low, high, x.shape[-2:])

class DenoisingAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),)

    def forward(self, x):
        reconstruction = self.decoder(self.encoder(x))
        return F.interpolate(reconstruction, size=x.shape[-2:], mode="bilinear", align_corners=False)

class DAEDeepLab(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, pretrained=False, noise_std=0.08):
        super().__init__()
        self.dae = DenoisingAutoencoder()
        self.segmenter = DeepLabV3Plus(num_classes=num_classes, pretrained=pretrained)
        self.noise_std = noise_std
    def forward(self, x):
        clean_target = to_unit_rgb(x)
        noisy = torch.clamp(clean_target + torch.randn_like(clean_target) * self.noise_std, 0.0, 1.0) if self.training else clean_target
        reconstruction = self.dae(from_unit_rgb(noisy))
        return self.segmenter(reconstruction)

def find_metadata():
    if not MSL_DIR.exists():
        raise FileNotFoundError(f"MSL directory not found: {MSL_DIR}\nExtract msl-images.zip into deeplearning/msl-images.")
    matches = list(MSL_DIR.rglob("test-calibrated-shuffled.txt"))
    if not matches:
        raise FileNotFoundError(f"Could not find test-calibrated-shuffled.txt inside {MSL_DIR}")
    if len(matches) > 1:
        raise RuntimeError("Multiple test metadata files found:\n" + "\n".join(str(p) for p in matches))
    print("Found MSL metadata:", matches[0])
    return matches[0]

def msl_samples(split="test"):
    metadata_name = f"{split}-calibrated-shuffled.txt"
    metadata_matches = list(MSL_DIR.rglob(metadata_name))
    if len(metadata_matches) != 1:
        raise FileNotFoundError(f"Expected one {metadata_name}, found {len(metadata_matches)}.")
    metadata_path = metadata_matches[0]
    keys = metadata_path.read_text().splitlines()
    entries = [(parts[0], int(parts[1])) for line in keys if len(parts := line.split()) >= 2 and parts[1] in {"8", "9"}]
    joblib_path = DATA_DIR / f"{split}-ground-horizon.joblib"
    if not joblib_path.exists():
        raise FileNotFoundError(f"Joblib file not found: {joblib_path}")
    rows = joblib.load(joblib_path)
    print(f"\nMetadata entries: {len(entries)}")
    print(f"Joblib entries: {len(rows)}")
    if len(entries) != len(rows):
        raise ValueError("Metadata and joblib lengths do not match.")
    ground_count = 0
    for index, ((key, class_id), row) in enumerate(zip(entries, rows, strict=True)):
        if row["class_id"] != class_id:
            raise ValueError(f"Class mismatch at index {index}: {key}")
        expected_sol = int(Path(key).name[:4])
        if row["sol"] != expected_sol:
            raise ValueError(f"Sol mismatch at index {index}: {key}")
        if class_id != 8:
            continue
        canvas = row["pixels"]
        if canvas.ndim != 3 or canvas.shape[0] != 3:
            raise ValueError(f"Unexpected pixel shape for {key}: {canvas.shape}")
        source_path = MSL_DIR / key
        if not source_path.exists():
            source_path = metadata_path.parent / key
        if not source_path.exists():
            matches = list(MSL_DIR.rglob(Path(key).name))
            if len(matches) != 1:
                raise FileNotFoundError(f"Could not uniquely locate MSL image: {key}")
            source_path = matches[0]
        with Image.open(source_path) as source:
            source = source.convert("RGB")
            width, height = source.size
            left = (canvas.shape[2] - width) // 2
            top = (canvas.shape[1] - height) // 2
            pixels = canvas[:, top:top + height, left:left + width]
            if not np.array_equal(pixels.transpose(1, 2, 0), np.asarray(source)):
                raise ValueError(f"Source pixels disagree with {key}")
        ground_count += 1
        yield pixels, {"source_index": index, "filename": key, "sol": row["sol"], "class_id": class_id}
    print(f"Validated ground images: {ground_count}")

def load_dae_deeplab():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"DAE-DeepLab model not found: {MODEL_PATH}")
    bundle = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    model_name = bundle.get("model_name", "dae_deeplab")
    if model_name != "dae_deeplab":
        raise ValueError(f"Expected model_name='dae_deeplab', got '{model_name}' in {MODEL_PATH}")
    model = DAEDeepLab(num_classes=bundle.get("num_classes", NUM_CLASSES), pretrained=False).to(DEVICE)
    model.load_state_dict(bundle["model_state_dict"], strict=True)
    model.eval()
    print("\nDAE-DeepLab model successfully loaded")
    print("Configuration:", bundle.get("config_name", "bs16_lr1e-4_noaug"))
    print("Best validation mIoU:", bundle.get("best_val_mean_iou", "N/A"))
    print("Device:", DEVICE)
    return model

def preprocess_image(pixels):
    image = torch.from_numpy(np.asarray(pixels).copy()).float().unsqueeze(0) / 255.0
    image = F.interpolate(image, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    return ((image - MEAN) / STD).to(DEVICE)

def create_visualizations(original, prediction):
    prediction_image = Image.fromarray(prediction.astype(np.uint8)).resize(original.size, resample=Image.Resampling.NEAREST)
    full_prediction = np.asarray(prediction_image)
    colored_mask_image = Image.fromarray(COLORS[full_prediction])
    overlay = Image.blend(original.convert("RGB"), colored_mask_image, alpha=0.45)
    return prediction_image, colored_mask_image, overlay, full_prediction

def main():
    print("MSL EXTERNAL INFERENCE — DAE-DEEPLAB ONLY")
    find_metadata()
    model = load_dae_deeplab()
    total_pixels = np.zeros(NUM_CLASSES, dtype=np.int64)
    images_per_class = np.zeros(NUM_CLASSES, dtype=np.int64)
    results = []
    print("\nStarting MSL ground image inference...\n")
    with torch.inference_mode():
        for image_number, (pixels, metadata) in enumerate(msl_samples("test"), start=1):
            original = Image.fromarray(pixels.transpose(1, 2, 0))
            logits = model(preprocess_image(pixels))
            prediction = logits.argmax(dim=1)[0].cpu().numpy()
            mask, colored_mask, overlay, full_prediction = create_visualizations(original, prediction)
            stem = Path(metadata["filename"]).stem
            mask.save(MASK_DIR / f"{stem}_mask.png")
            colored_mask.save(COLOR_DIR / f"{stem}_colored.png")
            overlay.save(OVERLAY_DIR / f"{stem}_overlay.png")
            pixel_counts = np.bincount(full_prediction.ravel(), minlength=NUM_CLASSES)
            total_pixels += pixel_counts
            for class_id in range(NUM_CLASSES):
                if pixel_counts[class_id] > 0:
                    images_per_class[class_id] += 1
            results.append({
                "filename": metadata["filename"],
                "sol": metadata["sol"],
                "original_width": original.width,
                "original_height": original.height,
                "predicted_classes": "; ".join(CLASSES[i] for i in range(NUM_CLASSES) if pixel_counts[i] > 0),
                "pixel_counts": "; ".join(map(str, pixel_counts.tolist())),})
            if image_number % 25 == 0:
                print(f"Processed {image_number} images...")
    total_images = len(results)
    if total_images == 0:
        raise RuntimeError("No ground images were processed.")
    summary_path = OUTPUT_DIR / "predictions_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["class_id", "class_name", "total_predicted_pixels", "percentage_of_pixels", "images_containing_class", "percentage_of_images"])
        all_pixels = total_pixels.sum()
        for class_id, class_name in enumerate(CLASSES):
            pct_pixels = (100 * total_pixels[class_id] / all_pixels) if all_pixels else 0.0
            pct_images = 100 * images_per_class[class_id] / total_images
            writer.writerow([class_id, class_name, int(total_pixels[class_id]), round(pct_pixels, 4), int(images_per_class[class_id]), round(pct_images, 2)])
    image_results_path = OUTPUT_DIR / "image_results.csv"
    with open(image_results_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["filename", "sol", "original_width", "original_height", "predicted_classes", "pixel_counts"])
        writer.writeheader()
        writer.writerows(results)
    print("\nINFERENCE COMPLETE (DAE-DEEPLAB)")
    print(f"Total images processed: {total_images}")
    for class_id, class_name in enumerate(CLASSES):
        pct = 100 * total_pixels[class_id] / total_pixels.sum()
        print(f"{class_name:28s} {images_per_class[class_id]:4d}/{total_images} images ({pct:6.2f}% of pixels)")
    print("\nOutputs saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()