
import cv2
import argparse


def main():
    parser = argparse.ArgumentParser(description="List available cameras")
    parser.add_argument(
        "--max",
        type=int,
        default=10,
        help="Maximum camera index"
    )
    args = parser.parse_args()
    
    available = []
    for i in range(args.max):
        
        cap = cv2.VideoCapture(i)
        
        if not cap.isOpened():
            print(f"Camera index {i:02d} not available")
            cap.release()
            continue

        ret, _ = cap.read()
        if not ret:
            print(f"Camera index {i:02d} opened but cannot read frames")
            cap.release()
            continue
        
        available.append(i)
        print(f"Camera index {i:02d} available")
        cap.release()
        
    print(f"Cameras found: {available}")
    

if __name__ == '__main__':
    main()