import cv2
import dlib
import numpy as np

# Load Dlib's face detector and landmark predictor
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("data/shape_predictor_68_face_landmarks.dat")

def get_landmarks(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)
    if len(faces) == 0:
        raise Exception("No face detected")
    return np.array([[p.x, p.y] for p in predictor(gray, faces[0]).parts()])

def apply_affine_transform(src, src_tri, dst_tri, size):
    warp_mat = cv2.getAffineTransform(np.float32(src_tri), np.float32(dst_tri))
    return cv2.warpAffine(src, warp_mat, (size[0], size[1]), None,
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

def warp_triangle(img1, img2, t1, t2):
    r1 = cv2.boundingRect(np.float32([t1]))
    r2 = cv2.boundingRect(np.float32([t2]))

    t1_rect = [(pt[0] - r1[0], pt[1] - r1[1]) for pt in t1]
    t2_rect = [(pt[0] - r2[0], pt[1] - r2[1]) for pt in t2]

    mask = np.zeros((r2[3], r2[2], 3), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.int32(t2_rect), (1.0, 1.0, 1.0), 16, 0)

    img1_rect = img1[r1[1]:r1[1]+r1[3], r1[0]:r1[0]+r1[2]]
    warped = apply_affine_transform(img1_rect, t1_rect, t2_rect, (r2[2], r2[3]))
    img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] = \
        img2[r2[1]:r2[1]+r2[3], r2[0]:r2[0]+r2[2]] * (1 - mask) + warped * mask

# Load images
src_img = cv2.imread("data/maxim_1.jpg")
dst_img = cv2.imread("data/maxim_2.jpg")
dst_img_warped = np.copy(dst_img)

# Get landmarks
src_points = get_landmarks(src_img)
dst_points = get_landmarks(dst_img)

# Triangulation (Delaunay)
rect = (0, 0, dst_img.shape[1], dst_img.shape[0])
subdiv = cv2.Subdiv2D(rect)
for p in dst_points:
    subdiv.insert(tuple(p))
triangles = subdiv.getTriangleList()

# Warp each triangle
for t in triangles:
    pts = [(int(t[i]), int(t[i+1])) for i in range(0, 6, 2)]
    idx = [np.where((dst_points == pt).all(axis=1))[0][0] for pt in pts if pt in dst_points.tolist()]
    if len(idx) == 3:
        t1 = [src_points[i] for i in idx]
        t2 = [dst_points[i] for i in idx]
        warp_triangle(src_img, dst_img_warped, t1, t2)
#. Jim facial transfer
cv2.imshow("Expression Transferred", dst_img_warped)
cv2.waitKey(0)
cv2.destroyAllWindows()