from ultralytics import YOLO
def main():
    model = YOLO('yolov8n.pt')
    results = model.train(
        data='direction.yaml', 
        epochs=100, 
        imgsz = 640, 
        batch = 8,
        lr0 = 0.01,
        patience = 20,
        optimizer = "SGD",
        mosaic = 1.0,
        device = 0,
        fliplr=0.0)

if __name__ == '__main__':
    main()