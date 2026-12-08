###########################
# MSL EXP #
# DeepLabV3+ / ResNet50 #
# KJB Dec 2026 #
###########################
from pathlib import Path
import csv, joblib, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from bestmodel import DeepLabV3Plus, CLASSES

# 1. PATHS AND CONFIGURATION
PROJECT_DIR=Path(__file__).resolve().parent
DATA_DIR=PROJECT_DIR/"deeplearning"
MSL_DIR=DATA_DIR/"msl-images"
JOBLIB_PATH=DATA_DIR/"test-ground-horizon.joblib"
MODEL_PATH=PROJECT_DIR/"best_deeplabv3plus_model.pt"
OUTPUT_DIR=PROJECT_DIR/"msl_predictions"/"test"
MASK_DIR=OUTPUT_DIR/"masks"
COLOR_DIR=OUTPUT_DIR/"colored_masks"
OVERLAY_DIR=OUTPUT_DIR/"overlays"
for folder in [MASK_DIR,COLOR_DIR,OVERLAY_DIR]: folder.mkdir(parents=True,exist_ok=True)
IMAGE_SIZE=224
DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES=len(CLASSES)
MEAN=torch.tensor([0.485,0.456,0.406]).view(1,3,1,1)
STD=torch.tensor([0.229,0.224,0.225]).view(1,3,1,1)
COLORS=np.array([
[230,25,75],[60,180,75],[255,225,25],[0,130,200],[245,130,48],[145,30,180],
[70,240,240],[240,50,230],[210,245,60],[250,190,212],[0,128,128],[220,190,255]
],dtype=np.uint8)

# 2. FIND MSL METADATA
def find_metadata():
    if not MSL_DIR.exists(): raise FileNotFoundError(f"MSL directory not found: {MSL_DIR}\nExtract msl-images.zip into deeplearning/msl-images.")
    matches=list(MSL_DIR.rglob("test-calibrated-shuffled.txt"))
    if not matches: raise FileNotFoundError(f"Could not find test-calibrated-shuffled.txt inside {MSL_DIR}")
    if len(matches)>1: raise RuntimeError("Multiple test metadata files found:\n"+"\n".join(str(p) for p in matches))
    metadata_path=matches[0]
    print("Found MSL metadata:",metadata_path)
    return metadata_path

# 3. LOAD MSL GROUND IMAGES
def msl_samples(split="test"):
    metadata_name=f"{split}-calibrated-shuffled.txt"
    metadata_matches=list(MSL_DIR.rglob(metadata_name))
    if len(metadata_matches)!=1: raise FileNotFoundError(f"Expected one {metadata_name}, found {len(metadata_matches)}.")
    metadata_path=metadata_matches[0]
    keys=metadata_path.read_text().splitlines()
    entries=[(parts[0],int(parts[1])) for line in keys if len(parts:=line.split())>=2 and parts[1] in {"8","9"}]
    joblib_path=DATA_DIR/f"{split}-ground-horizon.joblib"
    if not joblib_path.exists(): raise FileNotFoundError(f"Joblib file not found: {joblib_path}")
    rows=joblib.load(joblib_path)
    print(f"\nMetadata entries: {len(entries)}")
    print(f"Joblib entries: {len(rows)}")
    if len(entries)!=len(rows): raise ValueError("Metadata and joblib lengths do not match. Check that the files come from the same dataset split.")
    ground_count=0
    for index,((key,class_id),row) in enumerate(zip(entries,rows,strict=True)):
        if row["class_id"]!=class_id: raise ValueError(f"Class mismatch at index {index}: {key}")
        expected_sol=int(Path(key).name[:4])
        if row["sol"]!=expected_sol: raise ValueError(f"Sol mismatch at index {index}: {key}")
        if class_id!=8: continue
        canvas=row["pixels"]
        if canvas.ndim!=3 or canvas.shape[0]!=3: raise ValueError(f"Unexpected pixel shape for {key}: {canvas.shape}")
        source_path=MSL_DIR/key
        if not source_path.exists(): source_path=metadata_path.parent/key
        if not source_path.exists():
            matches=list(MSL_DIR.rglob(Path(key).name))
            if len(matches)!=1: raise FileNotFoundError(f"Could not uniquely locate MSL image: {key}")
            source_path=matches[0]
        with Image.open(source_path) as source:
            source=source.convert("RGB")
            width,height=source.size
            left=(canvas.shape[2]-width)//2
            top=(canvas.shape[1]-height)//2
            pixels=canvas[:,top:top+height,left:left+width]
            if not np.array_equal(pixels.transpose(1,2,0),np.asarray(source)): raise ValueError(f"Source pixels disagree with {key}")
        ground_count+=1
        yield pixels,None,{"source_index":index,"filename":key,"sol":row["sol"],"class_id":class_id,"source_path":str(source_path)}
    print(f"Validated ground images: {ground_count}")

# 4. LOAD BEST MODEL
def load_model():
    if not MODEL_PATH.exists(): raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    bundle=torch.load(MODEL_PATH,map_location=DEVICE,weights_only=False)
    model=DeepLabV3Plus(num_classes=bundle["num_classes"],pretrained=False).to(DEVICE)
    model.load_state_dict(bundle["model_state_dict"],strict=True)
    model.eval()
    print("\nModel successfully loaded")
    print("Architecture:",bundle["model_name"])
    print("Configuration:",bundle["config_name"])
    print("Best validation mIoU:",bundle["best_val_mean_iou"])
    print("Number of classes:",bundle["num_classes"])
    print("Device:",DEVICE)
    return model

# 5. PREPROCESS IMAGES
def preprocess_image(pixels):
    image=torch.from_numpy(np.asarray(pixels).copy()).float().unsqueeze(0)/255.0
    image=F.interpolate(image,size=(IMAGE_SIZE,IMAGE_SIZE),mode="bilinear",align_corners=False)
    return ((image-MEAN)/STD).to(DEVICE)

# 6. CREATE SEGMENTATION VISUALIZATIONS
def create_visualizations(original,prediction):
    prediction_image=Image.fromarray(prediction.astype(np.uint8)).resize(original.size,resample=Image.Resampling.NEAREST)
    prediction=np.asarray(prediction_image)
    colored_mask_image=Image.fromarray(COLORS[prediction])
    overlay=Image.blend(original.convert("RGB"),colored_mask_image,alpha=0.45)
    return prediction_image,colored_mask_image,overlay,prediction

# 7. RUN INFERENCE
def main():
    print("MSL EXTERNAL GENERALIZATION EXPERIMENT")
    find_metadata()
    model=load_model()
    total_pixels=np.zeros(NUM_CLASSES,dtype=np.int64)
    images_per_class=np.zeros(NUM_CLASSES,dtype=np.int64)
    results=[]
    print("\nStarting MSL ground image inference...\n")
    with torch.inference_mode():
        for image_number,(pixels,_,metadata) in enumerate(msl_samples("test"),start=1):
            original=Image.fromarray(pixels.transpose(1,2,0))
            logits=model(preprocess_image(pixels))
            prediction=logits.argmax(dim=1)[0].cpu().numpy()
            mask,colored_mask,overlay,full_prediction=create_visualizations(original,prediction)
            filename=Path(metadata["filename"]).stem
            mask.save(MASK_DIR/f"{filename}_mask.png")
            colored_mask.save(COLOR_DIR/f"{filename}_colored.png")
            overlay.save(OVERLAY_DIR/f"{filename}_overlay.png")
            pixel_counts=np.bincount(full_prediction.ravel(),minlength=NUM_CLASSES)
            total_pixels+=pixel_counts
            for class_id in range(NUM_CLASSES):
                if pixel_counts[class_id]>0: images_per_class[class_id]+=1
            results.append({
                "filename":metadata["filename"],"sol":metadata["sol"],
                "original_width":original.width,"original_height":original.height,
                "predicted_classes":[CLASSES[i] for i in range(NUM_CLASSES) if pixel_counts[i]>0],
                "pixel_counts":pixel_counts.tolist()
            })
            if image_number%25==0: print(f"Processed {image_number} images...")

    # 8. SAVE SUMMARY
    total_images=len(results)
    if total_images==0: raise RuntimeError("No ground images were processed.")
    summary_path=OUTPUT_DIR/"predictions_summary.csv"
    with open(summary_path,"w",newline="",encoding="utf-8") as file:
        writer=csv.writer(file)
        writer.writerow(["class_id","class_name","total_predicted_pixels","percentage_of_pixels","images_containing_class","percentage_of_images"])
        all_pixels=total_pixels.sum()
        for class_id,class_name in enumerate(CLASSES):
            percentage_pixels=(100*total_pixels[class_id]/all_pixels) if all_pixels else 0
            percentage_images=(100*images_per_class[class_id]/total_images)
            writer.writerow([class_id,class_name,int(total_pixels[class_id]),round(percentage_pixels,4),int(images_per_class[class_id]),round(percentage_images,2)])
    image_results_path=OUTPUT_DIR/"image_results.csv"
    with open(image_results_path,"w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,fieldnames=["filename","sol","original_width","original_height","predicted_classes","pixel_counts"])
        writer.writeheader()
        for result in results:
            writer.writerow({**result,"predicted_classes":"; ".join(result["predicted_classes"]),"pixel_counts":"; ".join(map(str,result["pixel_counts"]))})

    # 9. PRINT FINAL RESULTS
    print("INFERENCE COMPLETE")
    print(f"Total images processed: {total_images}")
    print("\nCLASS PREDICTION SUMMARY")
    for class_id,class_name in enumerate(CLASSES):
        percentage=100*total_pixels[class_id]/total_pixels.sum()
        print(f"{class_name:28s} {images_per_class[class_id]:4d}/{total_images} images ({percentage:6.2f}% of pixels)")
    print("\nOutput locations:")
    print("Masks: ",MASK_DIR)
    print("Colored: ",COLOR_DIR)
    print("Overlays: ",OVERLAY_DIR)
    print("Summary: ",summary_path)
    print("Image data: ",image_results_path)
    print("\nExperiment completed successfully!")

if __name__=="__main__": main()