import cv2 as cv
import numpy as np

def coords_from_file(filename, width=512, height=512):
    landmarks = []
    with open(filename, 'r') as file:
        data = file.read()
        vals = data.split()
        for i in range(0, len(vals)//2):
            x = float(vals[i*2]) * height
            y = float(vals[i*2+1]) * width
            landmarks.append((x, y))
    return landmarks


def draw_landmarks_wlfw(img, landmarks):
    for i, (x, y) in enumerate(landmarks):
        cv.circle(img, (int(x), int(y)), 2, (0, 0, 255), -1)
        cv.putText(img, f"{i+1}", (int(x), int(y)), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv.LINE_AA)

    # Jaw
    for i in range(0, 32):
        if i < len(landmarks) - 1:
            cv.line(img, (int(landmarks[i][0]), int(landmarks[i][1])), (int(landmarks[i+1][0]), int(landmarks[i+1][1])), (0, 255, 0), 2)

    # Left eyebrow
    for i in range(33, 41):
        if i < len(landmarks) - 1:
            cv.line(img, (int(landmarks[i][0]), int(landmarks[i][1])), (int(landmarks[i+1][0]), int(landmarks[i+1][1])), (0, 255, 0), 2)

    cv.line(img, (int(landmarks[41][0]), int(landmarks[41][1])), (int(landmarks[33][0]), int(landmarks[33][1])), (0, 255, 0), 2)

    # Right eyebrow
    for i in range(43, 50):
        if i < len(landmarks) - 1:
            cv.line(img, (int(landmarks[i][0]), int(landmarks[i][1])), (int(landmarks[i+1][0]), int(landmarks[i+1][1])), (0, 255, 0), 2)
    
    cv.line(img, (int(landmarks[50][0]), int(landmarks[50][1])), (int(landmarks[43][0]), int(landmarks[43][1])), (0, 255, 0), 2)
    
    # Nose
    for i in range(51, 59):
        if i < len(landmarks) - 1:
            cv.line(img, (int(landmarks[i][0]), int(landmarks[i][1])), (int(landmarks[i+1][0]), int(landmarks[i+1][1])), (0, 255, 0), 2)
    
    cv.line(img, (int(landmarks[59][0]), int(landmarks[59][1])), (int(landmarks[54][0]), int(landmarks[54][1])), (0, 255, 0), 2)
    
    # Left eye
    for i in range(60, 67):
        if i < len(landmarks) - 1:
            cv.line(img, (int(landmarks[i][0]), int(landmarks[i][1])), (int(landmarks[i+1][0]), int(landmarks[i+1][1])), (0, 255, 0), 2)

    cv.line(img, (int(landmarks[67][0]), int(landmarks[67][1])), (int(landmarks[60][0]), int(landmarks[60][1])), (0, 255, 0), 2)

    # Right eye
    for i in range(68, 75):
        if i < len(landmarks) - 1:
            cv.line(img, (int(landmarks[i][0]), int(landmarks[i][1])), (int(landmarks[i+1][0]), int(landmarks[i+1][1])), (0, 255, 0), 2)

    cv.line(img, (int(landmarks[75][0]), int(landmarks[75][1])), (int(landmarks[68][0]), int(landmarks[68][1])), (0, 255, 0), 2)

    # Mouth outer
    for i in range(76, 87):
        if i < len(landmarks) - 1:
            cv.line(img, (int(landmarks[i][0]), int(landmarks[i][1])), (int(landmarks[i+1][0]), int(landmarks[i+1][1])), (0, 255, 0), 2)

    cv.line(img, (int(landmarks[87][0]), int(landmarks[87][1])), (int(landmarks[76][0]), int(landmarks[76][1])), (0, 255, 0), 2)

    # Mouth inner 
    for i in range(88, 95):
        if i < len(landmarks) - 1:
            cv.line(img, (int(landmarks[i][0]), int(landmarks[i][1])), (int(landmarks[i+1][0]), int(landmarks[i+1][1])), (0, 255, 0), 2)
            
    cv.line(img, (int(landmarks[95][0]), int(landmarks[95][1])), (int(landmarks[88][0]), int(landmarks[88][1])), (0, 255, 0), 2)
    
    # Center left eye
    cv.circle(img, (int(landmarks[96][0]), int(landmarks[96][1])), 2, (255, 0, 0), -1)
    
    # Center righht eye
    cv.circle(img, (int(landmarks[97][0]), int(landmarks[97][1])), 2, (255, 0, 0), -1)


def draw_landmarks_w300(img, landmarks):
    for i, (x, y) in enumerate(landmarks):
        cv.circle(img, (int(x), int(y)), 2, (0, 0, 255), -1)
        cv.putText(img, f"{i+1}", (int(x), int(y)), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv.LINE_AA)
    
    # Jaw
    for i in range(0, 16):
        if i < len(landmarks) - 1:
            cv.line(img, (int(landmarks[i][0]), int(landmarks[i][1])), (int(landmarks[i+1][0]), int(landmarks[i+1][1])), (0, 255, 0), 2)
    
    # Left eyebrow  
    for i in range(17, 21):
        if i < len(landmarks) - 1:
            cv.line(img, (int(landmarks[i][0]), int(landmarks[i][1])), (int(landmarks[i+1][0]), int(landmarks[i+1][1])), (0, 255, 0), 2)
            
    # Right eyebrow  
    for i in range(22, 26):
        if i < len(landmarks) - 1:
            cv.line(img, (int(landmarks[i][0]), int(landmarks[i][1])), (int(landmarks[i+1][0]), int(landmarks[i+1][1])), (0, 255, 0), 2)
            
    # Nose  
    for i in range(27, 35):
        if i < len(landmarks) - 1:
            cv.line(img, (int(landmarks[i][0]), int(landmarks[i][1])), (int(landmarks[i+1][0]), int(landmarks[i+1][1])), (0, 255, 0), 2)
    cv.line(img, (int(landmarks[35][0]), int(landmarks[35][1])), (int(landmarks[30][0]), int(landmarks[30][1])), (0, 255, 0), 2)
    
    # Left eye
    for i in range(36, 41):
        if i < len(landmarks) - 1:
            cv.line(img, (int(landmarks[i][0]), int(landmarks[i][1])), (int(landmarks[i+1][0]), int(landmarks[i+1][1])), (0, 255, 0), 2)
    cv.line(img, (int(landmarks[41][0]), int(landmarks[41][1])), (int(landmarks[36][0]), int(landmarks[36][1])), (0, 255, 0), 2)
    
    # Right eye
    for i in range(42, 47):
        if i < len(landmarks) - 1:
            cv.line(img, (int(landmarks[i][0]), int(landmarks[i][1])), (int(landmarks[i+1][0]), int(landmarks[i+1][1])), (0, 255, 0), 2)
    cv.line(img, (int(landmarks[47][0]), int(landmarks[47][1])), (int(landmarks[42][0]), int(landmarks[42][1])), (0, 255, 0), 2)
         
    # Mouth outer   
    for i in range(48, 59):
        if i < len(landmarks) - 1:
            cv.line(img, (int(landmarks[i][0]), int(landmarks[i][1])), (int(landmarks[i+1][0]), int(landmarks[i+1][1])), (0, 255, 0), 2)
    cv.line(img, (int(landmarks[59][0]), int(landmarks[59][1])), (int(landmarks[48][0]), int(landmarks[48][1])), (0, 255, 0), 2)

    # Mouth inner
    for i in range(60, 67):
        if i < len(landmarks) - 1:
            cv.line(img, (int(landmarks[i][0]), int(landmarks[i][1])), (int(landmarks[i+1][0]), int(landmarks[i+1][1])), (0, 255, 0), 2)
    cv.line(img, (int(landmarks[67][0]), int(landmarks[67][1])), (int(landmarks[60][0]), int(landmarks[60][1])), (0, 255, 0), 2)
            


def main():

    img_wlfw = np.zeros((512, 512, 3), np.uint8)
    img_wlfw.fill(255)
    
    img_w300 = np.zeros((512, 512, 3), np.uint8)
    img_w300.fill(255)

    landmarks_wlfw = coords_from_file( 'data/landmarks_wflw.txt')
    landmarks_w300 = coords_from_file('data/landmarks_300w.txt')
    
    draw_landmarks_wlfw(img_wlfw, landmarks_wlfw)
    draw_landmarks_w300(img_w300, landmarks_w300)
    
    print("Landmarks WFLW:", len(landmarks_wlfw))
    print("Landmarks 300W:", len(landmarks_w300))

    cv.imwrite('output/wflw_output.png', img_wlfw)
    cv.imwrite('output/w300_output.png', img_w300)

if __name__ == "__main__":
    main() 