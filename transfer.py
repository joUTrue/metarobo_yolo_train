# filepath: f:\Project\metarobo\windows_v1.8.1\dataset\convert_voc_to_yolo.py
import os
import xml.etree.ElementTree as ET

classes = ['left', 'right']  # direction.yaml의 names와 동일하게

def convert(size, box):
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[2]) / 2.0
    y = (box[1] + box[3]) / 2.0
    w = box[2] - box[0]
    h = box[3] - box[1]
    x = x * dw
    w = w * dw
    y = y * dh
    h = h * dh
    return (x, y, w, h)

xml_folder = './labels'
out_folder = './labels_yolo'
os.makedirs(out_folder, exist_ok=True)

for xml_file in os.listdir(xml_folder):
    if not xml_file.endswith('.xml'):
        continue
    tree = ET.parse(os.path.join(xml_folder, xml_file))
    root = tree.getroot()
    size = root.find('size')
    w = int(size.find('width').text)
    h = int(size.find('height').text)

    with open(os.path.join(out_folder, xml_file.replace('.xml', '.txt')), 'w') as out_file:
        for obj in root.iter('object'):
            cls = obj.find('name').text
            if cls not in classes:
                continue
            cls_id = classes.index(cls)
            xmlbox = obj.find('bndbox')
            b = (float(xmlbox.find('xmin').text), float(xmlbox.find('ymin').text),
                 float(xmlbox.find('xmax').text), float(xmlbox.find('ymax').text))
            bb = convert((w, h), b)
            out_file.write(f"{cls_id} {' '.join([str(round(a, 6)) for a in bb])}\n")