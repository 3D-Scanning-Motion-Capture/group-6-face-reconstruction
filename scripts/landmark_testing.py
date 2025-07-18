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


def draw_landmarks_with_indices(img, landmarks):
    for i, (x, y) in enumerate(landmarks):
        cv.circle(img, (int(x), int(y)), 2, (0, 0, 255), -1)
        cv.putText(img, f"{i+1}", (int(x), int(y)), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv.LINE_AA)


def draw_line(img, landmarks):
    for i in range(len(landmarks)-1):
            cv.line(img, (int(landmarks[i][0]), int(landmarks[i][1])), (int(landmarks[i+1][0]), int(landmarks[i+1][1])), (0, 255, 0), 2)

def draw_loop(img, landmarks):
    draw_line(img, landmarks)
    cv.line(img, (int(landmarks[0][0]), int(landmarks[0][1])), (int(landmarks[-1][0]), int(landmarks[-1][1])), (0, 255, 0), 2)



def draw_landmarks_wlfw(img, landmarks):

    draw_landmarks_with_indices(img, landmarks)
    draw_line(img, landmarks[:33]) # Jaw
    draw_loop(img, landmarks[33:41]) # Left eyebrow
    draw_loop(img, landmarks[43:50]) # Right eyebrow
    draw_line(img, landmarks[51:55]) # Nose bridge
    draw_loop(img, landmarks[54:60]) # Nose tip
    draw_loop(img, landmarks[60:67]) # Left eye
    draw_loop(img, landmarks[68:75]) # Right eye
    draw_loop(img, landmarks[76:87]) # Mouth outer
    draw_loop(img, landmarks[88:95]) # Mouth inner
    cv.circle(img, (int(landmarks[96][0]), int(landmarks[96][1])), 2, (255, 0, 0), -1) # Center left eye
    cv.circle(img, (int(landmarks[97][0]), int(landmarks[97][1])), 2, (255, 0, 0), -1) # Center right eye


def draw_landmarks_w300(img, landmarks):

    draw_landmarks_with_indices(img, landmarks)
    draw_line(img, landmarks[:17]) # Jaw
    draw_line(img, landmarks[17:22]) # Left eyebrow
    draw_line(img, landmarks[22:27]) # Right eyebrow
    draw_line(img, landmarks[27:31]) # Nose bridge
    draw_loop(img, landmarks[30:36]) # Nose tip
    draw_loop(img, landmarks[36:42]) # Left eye
    draw_loop(img, landmarks[42:48]) # Right eye
    draw_loop(img, landmarks[48:60]) # Mouth outer
    draw_loop(img, landmarks[60:68]) # Mouth inner
    

def draw_filtered_landmarks(img, landmarks):
    draw_landmarks_with_indices(img, landmarks)
    draw_loop(img, landmarks[:12])  # Outer mouth   : 12
    draw_line(img, landmarks[12:16])  # Nose bridge : 4
    draw_loop(img, landmarks[15:25])  # Nose tip    : 5


def get_only_same_landmarks(landmarks_wflw, landmarks_w300):
    
    wflw = []
    w300 = []
    
    # outer mouth landmarks
    for i in range(0, 12):
        wflw.append(landmarks_wflw[i+76])
        w300.append(landmarks_w300[i+48])
        
    # nose landmarks
    for i in range(0, 9):
        wflw.append(landmarks_wflw[i+51])
        w300.append(landmarks_w300[i+27])

    return (wflw, w300)
    

def main():

    images = [np.full((512, 512, 3), 255, np.uint8) for _ in range(5)]
    img_wlfw = images[0]
    img_w300 = images[1]        
    img_wlfw_filtered = images[2]
    img_w300_filtered = images[3]
    only_same_landmarks = images[4]

    landmarks_wlfw = coords_from_file( 'data/landmarks_wflw.txt')
    landmarks_w300 = coords_from_file('data/landmarks_300w.txt')
    landmarks_wflw_filtered, landmarks_w300_filtered = get_only_same_landmarks(landmarks_wlfw, landmarks_w300)
    
    draw_filtered_landmarks(img_wlfw_filtered, landmarks_wflw_filtered)
    draw_filtered_landmarks(img_w300_filtered, landmarks_w300_filtered)
    draw_landmarks_wlfw(img_wlfw, landmarks_wlfw)
    draw_landmarks_w300(img_w300, landmarks_w300)

    draw_landmarks_with_indices(only_same_landmarks, landmarks_wlfw[33:])

    print("Landmarks WFLW:", len(landmarks_wlfw))
    print("Landmarks 300W:", len(landmarks_w300))
    print("Filtered WFLW:", len(landmarks_wflw_filtered))
    print("Filtered 300W:", len(landmarks_w300_filtered))

    cv.imwrite('output/wflw_output.png', img_wlfw)
    cv.imwrite('output/w300_output.png', img_w300)
    cv.imwrite('output/wflw_filtered_output.png', img_wlfw_filtered)
    cv.imwrite('output/w300_filtered_output.png', img_w300_filtered)
    cv.imwrite('output/only_same_landmarks.png', only_same_landmarks)
    
if __name__ == "__main__":
    main() 