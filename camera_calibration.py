import cv2
import numpy as np
import glob
import os

CHECKERBOARD = (6, 8)
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

objpoints = []
imgpoints = []

objp = np.zeros((1, CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[0, :, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)

# glob으로 이미지 파일 경로 읽기
script_dir = os.path.dirname(os.path.abspath(__file__))
img_dir = os.path.join(script_dir, "images")  # images 폴더가 스크립트 폴더 하위에 있다고 가정
images = glob.glob(os.path.join(img_dir, "*.jpg"))

print("읽은 이미지들:", images)  # 디버그용: 실제 경로들이 잘 들어왔는지 확인

last_gray = None  # 나중 보정을 위해 마지막 gray 이미지 사이즈 저장

for fname in images:
    img = cv2.imread(fname)
    if img is None:
        print(f"이미지를 불러오지 못함: {fname}")
        continue

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    last_gray = gray  # 마지막 이미지를 보관

    ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)
    if not ret:
        print(f"코너를 찾지 못함: {fname}")
        continue

    corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    objpoints.append(objp)
    imgpoints.append(corners2)

    cv2.drawChessboardCorners(img, CHECKERBOARD, corners2, ret)
    cv2.imshow('corner', img)
    cv2.waitKey(500)

cv2.destroyAllWindows()

# 보정 수행 전에 imgpoints / objpoints 비었는지 확인
if len(objpoints) == 0 or len(imgpoints) == 0:
    print("보정할 충분한 코너 포인트가 없음")
    exit()

# 이미지 크기 (width, height)
if last_gray is None:
    print("gray 이미지가 하나도 없음")
    exit()

ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, last_gray.shape[::-1], None, None
)

print("보정 완료, 내부 매트릭스:", mtx)
print("왜곡 계수:", dist)
