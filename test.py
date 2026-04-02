from ultralytics import YOLO

def main():
    model = YOLO("best.pt")
    metrics = model.val(
        data="direction.yaml",
        split="test",  # test 세트 평가
        imgsz=640,
        device=0,
    )

    print("mAP50-95:", metrics.box.map)
    print("mAP50:", metrics.box.map50)
    print("mAP75:", metrics.box.map75)
    print("per-class mAP:", metrics.box.maps)

if __name__ == "__main__":
    main()
