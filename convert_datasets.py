import os
import xml.etree.ElementTree as ET
from pathlib import Path
import shutil

# ==================== CONFIG ====================
CLASSES = ['RBC', 'WBC', 'Platelets']  # thứ tự chuẩn theo bài báo

# ==================== HÀM CONVERT ====================
def convert_box(size, box):
    dw = 1.0 / size[0]
    dh = 1.0 / size[1]
    x = (box[0] + box[1]) / 2.0 * dw
    y = (box[2] + box[3]) / 2.0 * dh
    w = (box[1] - box[0]) * dw
    h = (box[3] - box[2]) * dh
    return x, y, w, h

def convert_xml_to_yolo(xml_path, out_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find('size')
    w = int(size.find('width').text)
    h = int(size.find('height').text)

    lines = []
    for obj in root.iter('object'):
        cls_name = obj.find('name').text.strip()
        # map tên class về đúng
        if cls_name not in CLASSES:
            # thử map tên khác nhau
            name_map = {
                'WBC': 'WBC', 'RBC': 'RBC', 'Platelets': 'Platelets',
                'Platelet': 'Platelets', 'platelet': 'Platelets',
                'rbc': 'RBC', 'wbc': 'WBC'
            }
            cls_name = name_map.get(cls_name, None)
            if cls_name is None:
                print(f"  [SKIP] Unknown class in {xml_path}")
                continue

        cls_id = CLASSES.index(cls_name)
        b = obj.find('bndbox')
        box = (float(b.find('xmin').text), float(b.find('xmax').text),
               float(b.find('ymin').text), float(b.find('ymax').text))
        bb = convert_box((w, h), box)
        lines.append(f"{cls_id} {' '.join(f'{x:.6f}' for x in bb)}")

    with open(out_path, 'w') as f:
        f.write('\n'.join(lines))

def copy_and_convert(img_src, ann_src, img_dst, lbl_dst):
    os.makedirs(img_dst, exist_ok=True)
    os.makedirs(lbl_dst, exist_ok=True)
    count = 0
    for xml_file in Path(ann_src).glob('*.xml'):
        stem = xml_file.stem
        img_file = Path(img_src) / (stem + '.jpg')
        if not img_file.exists():
            print(f"  [MISS] {img_file}")
            continue
        shutil.copy(img_file, Path(img_dst) / img_file.name)
        convert_xml_to_yolo(xml_file, Path(lbl_dst) / (stem + '.txt'))
        count += 1
    print(f"  Done: {count} files")

# ==================== BCCD ====================
print("\n===== BCCD =====")
BASE_BCCD = r'D:\CST-YOLO\datasets\BCCD_Dataset\BCCD'
IMG_DIR   = BASE_BCCD + r'\JPEGImages'
ANN_DIR   = BASE_BCCD + r'\Annotations'
SETS_DIR  = BASE_BCCD + r'\ImageSets\Main'
OUT_BCCD  = r'D:\CST-YOLO\datasets\BCCD'

def bccd_split(split_name, out_split):
    txt_file = os.path.join(SETS_DIR, split_name + '.txt')
    if not os.path.exists(txt_file):
        print(f"  [SKIP] {txt_file} not found")
        return
    with open(txt_file) as f:
        names = [l.strip() for l in f if l.strip()]

    img_out = os.path.join(OUT_BCCD, 'images', out_split)
    lbl_out = os.path.join(OUT_BCCD, 'labels', out_split)
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)
    count = 0
    for stem in names:
        xml_file = os.path.join(ANN_DIR, stem + '.xml')
        img_file = os.path.join(IMG_DIR, stem + '.jpg')
        if not os.path.exists(xml_file) or not os.path.exists(img_file):
            continue
        shutil.copy(img_file, os.path.join(img_out, stem + '.jpg'))
        convert_xml_to_yolo(xml_file, os.path.join(lbl_out, stem + '.txt'))
        count += 1
    print(f"  {out_split}: {count} files")

bccd_split('train', 'train')
bccd_split('val',   'val')
bccd_split('test',  'test')

# Tạo bccd.yaml
with open(r'D:\CST-YOLO\datasets\BCCD\bccd.yaml', 'w') as f:
    f.write("""train: D:/CST-YOLO/datasets/BCCD/images/train
val: D:/CST-YOLO/datasets/BCCD/images/val
test: D:/CST-YOLO/datasets/BCCD/images/test

nc: 3
names: ['RBC', 'WBC', 'Platelets']
""")
print("  bccd.yaml created")

# ==================== CBC ====================
print("\n===== CBC =====")
BASE_CBC = r'D:\CST-YOLO\datasets\Complete-Blood-Cell-Count-Dataset'
OUT_CBC  = r'D:\CST-YOLO\datasets\CBC'

print("  Training ->")
copy_and_convert(
    BASE_CBC + r'\Training\Images',
    BASE_CBC + r'\Training\Annotations',
    OUT_CBC + r'\images\train',
    OUT_CBC + r'\labels\train'
)
print("  Testing ->")
copy_and_convert(
    BASE_CBC + r'\Testing\Images',
    BASE_CBC + r'\Testing\Annotations',
    OUT_CBC + r'\images\test',
    OUT_CBC + r'\labels\test'
)
print("  Validation ->")
copy_and_convert(
    BASE_CBC + r'\Validation\Images',
    BASE_CBC + r'\Validation\Annotations',
    OUT_CBC + r'\images\val',
    OUT_CBC + r'\labels\val'
)

# Tạo cbc.yaml
with open(r'D:\CST-YOLO\datasets\CBC\cbc.yaml', 'w') as f:
    f.write("""train: D:/CST-YOLO/datasets/CBC/images/train
val: D:/CST-YOLO/datasets/CBC/images/val
test: D:/CST-YOLO/datasets/CBC/images/test

nc: 3
names: ['RBC', 'WBC', 'Platelets']
""")
print("  cbc.yaml created")

print("\n===== XONG! =====")