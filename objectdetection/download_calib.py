import os
from datasets import load_dataset

os.makedirs("calib_images", exist_ok=True)

# تحميل صور حقيقية من مجموعة VisDrone الجوية بالبث المباشر (بدون تنزيل القاعدة كاملة)
ds = load_dataset("Voxel51/VisDrone2019-DET", split="train", streaming=True)

count = 0
for item in ds:
    img = item["image"].convert("RGB")
    # التأكد من أن الصورة ذات أبعاد حقيقية صالحة
    if img.width >= 320 and img.height >= 320:
        img.save(f"calib_images/aerial_{count:02d}.jpg")
        count += 1
        print(f"Saved calib_images/aerial_{count:02d}.jpg ({img.width}x{img.height})")
    if count >= 25:
        break

print(f"\nتم تحميل {count} صورة جوية علوية بنجاح داخل مجلد calib_images/")
