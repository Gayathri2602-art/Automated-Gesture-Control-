import cv2
import numpy as np
from pynput import mouse, keyboard
from pynput.keyboard import Key

keyboards = keyboard.Controller()
mouses = mouse.Controller()


def index_threshhold(conf, index, pre):
    if index == 1:
        return index if pre == 1 else 5
    elif index == 0:
        return index if pre == 0 else 5
    elif index == 2:
        return index if conf[0] > 0.85 else 5
    elif index == 3:
        return index if conf[0] > 0.95 else 5
    elif index == 4:
        return index if conf[0] > 0.96 else 5
    return 5


def puttext_on(conf, index, classes, frame, font):
    cv2.putText(frame, "confidence: " + str(conf), (10, 100), font, 0.7, (0, 255, 0), 2, 1)
    cv2.putText(frame, "gesture class: " + classes[index], (10, 50), font, 0.7, (0, 255, 0), 2, 1)


def controll_PC(index):
    if index == 0:
        keyboards.press(Key.ctrl_r)
        keyboards.press(Key.down)
        keyboards.release(Key.ctrl_r)
        keyboards.release(Key.down)
        return "volume down"
    elif index == 1:
        keyboards.press(Key.ctrl_r)
        keyboards.press(Key.up)
        keyboards.release(Key.ctrl_r)
        keyboards.release(Key.up)
        return "volume up"
    elif index == 2:
        mouses.press(mouse.Button.left)
        mouses.release(mouse.Button.left)
    elif index == 3:
        keyboards.press(Key.ctrl_r)
        keyboards.press(Key.left)
        keyboards.release(Key.ctrl_r)
        keyboards.release(Key.left)
        return "previous"
    elif index == 4:
        keyboards.press(Key.ctrl_r)
        keyboards.press(Key.right)
        keyboards.release(Key.ctrl_r)
        keyboards.release(Key.right)
        return "next"