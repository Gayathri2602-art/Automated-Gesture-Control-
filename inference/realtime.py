import cv2
import numpy as np
import time
from keras.models import load_model
import inference.switch_1 as switch_1

def run():
    font = cv2.FONT_HERSHEY_SIMPLEX
    img_rows, img_cols = 125, 57

    model1_path = "saved_model/3DCNN_LRN_300_6_jester"
    model2_path = "saved_model/3DCNN_HRN_300_6_jester"
    model1 = load_model(model1_path)
    model2 = load_model(model2_path)

    class_file = "class_jester_6_300.csv"
    with open(class_file) as f:
        classes = f.readlines()
    classes = [c.strip() for c in classes]

    cap = cv2.VideoCapture(0)
    cv2.namedWindow("Original", cv2.WINDOW_NORMAL)
    cap.set(3, 640)
    cap.set(4, 480)

    framecount = 0
    fps = ""
    start = time.time()
    frames = []
    max_conf = 1
    real_index = 5
    pre = 0
    quietMode = False

    while True:
        ret, frame = cap.read()
        frame = cv2.flip(frame, 3)
        frame = cv2.resize(frame, (640, 480))

        framecount += 1
        end = time.time()
        if (end - start) >= 1:
            fps = "FPS:%s" % framecount
            start = time.time()
            framecount = 0

        cv2.putText(frame, fps, (10, 20), font, 0.7, (0, 255, 0), 2, 1)

        image = cv2.resize(frame, (img_rows, img_cols), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        frames.append(gray)

        if len(frames) == 16:
            X_tr = [np.array(frames)]
            frames = []
            X_train = np.array(X_tr)
            train_set = np.zeros((1, 16, img_cols, img_rows, 3))
            train_set[0] = X_train[0]
            train_set = train_set.astype("float32")
            train_set -= 108.13708
            train_set /= 146.86292

            result_1 = model1.predict(train_set)
            result_2 = model2.predict(train_set)
            num = np.argmax(result_1 + result_2, axis=1)
            max_conf = np.max((result_1 + result_2) / 2, axis=1)

            print(classes[int(num[0])])
            real_index = switch_1.index_threshhold(max_conf, int(num[0]), pre)
            pre = int(num[0])

        switch_1.puttext_on(max_conf, real_index, classes, frame, font)

        if not quietMode:
            cv2.imshow("Original", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        elif key == ord("q"):
            quietMode = not quietMode

    cap.release()
    cv2.destroyAllWindows()