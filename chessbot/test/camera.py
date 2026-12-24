"""
Display live camera footage.

python -m chessbot.test.camera --camera 2  # q to quit
"""


import cv2
import argparse

def main():
    
    parser = argparse.ArgumentParser(description="Display live camera footage")
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera index (default: 0)"
    )
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        print(f"Error: Cannot open camera {args.camera}")
        return

    print(f"Displaying camera {args.camera}. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Error: Cannot read frame.")
            break

        cv2.imshow(f"Camera {args.camera}", frame)

        # Press 'q' to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
