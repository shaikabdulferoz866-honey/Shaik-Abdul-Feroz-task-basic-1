"""Color inspection and HSV segmentation, independent of the GUI."""
from pathlib import Path
import cv2
import numpy as np
from matplotlib.colors import CSS4_COLORS

# Sorted names make equivalent RGB aliases deterministic.
NAMES = sorted(CSS4_COLORS)
PALETTE = np.array([[int(CSS4_COLORS[n][i:i+2],16) for i in (1,3,5)] for n in NAMES], dtype=np.int32)

def load_image(path):
    p = Path(path)
    if not p.is_file():
        raise ValueError(f'Image does not exist: {p}')
    try:
        image = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error) as exc:
        raise ValueError(f'Cannot read image: {p}') from exc
    if image is None:
        raise ValueError(f'Invalid or corrupt image: {p}')
    return image

def validate_image(image):
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
        raise ValueError('Expected a nonempty uint8 BGR image with three channels.')

def nearest_name(rgb):
    a = np.asarray(rgb)
    if a.shape != (3,) or not np.issubdtype(a.dtype, np.number) or not np.all(np.isfinite(a)) or np.any(a < 0) or np.any(a > 255):
        raise ValueError('RGB must contain three numbers in 0–255.')
    d = np.sum((PALETTE-a.astype(float))**2, axis=1)
    i = int(np.argmin(d))
    return NAMES[i], float(np.sqrt(d[i]))

def inspect_pixel(image, x, y):
    validate_image(image)
    if not isinstance(x,(int,np.integer)) or not isinstance(y,(int,np.integer)) or not (0 <= x < image.shape[1] and 0 <= y < image.shape[0]):
        raise ValueError('Pixel coordinates outside image.')
    b,g,r = map(int,image[y,x])
    h,s,v = map(int,cv2.cvtColor(image[y:y+1,x:x+1],cv2.COLOR_BGR2HSV)[0,0])
    name, distance = nearest_name((r,g,b))
    return dict(x=int(x),y=int(y),name=name,R=r,G=g,B=b,H=h,S=s,V=v,hex=f'#{r:02X}{g:02X}{b:02X}',rgb_distance=distance)

def hsv_mask(image, low=(0,100,100), high=(10,255,255)):
    validate_image(image)
    a,b = np.asarray(low),np.asarray(high)
    limits=np.array([179,255,255])
    if a.shape!=(3,) or b.shape!=(3,) or not np.issubdtype(a.dtype,np.integer) or not np.issubdtype(b.dtype,np.integer) or np.any(a<0) or np.any(b<0) or np.any(a>limits) or np.any(b>limits) or np.any(a[1:]>b[1:]):
        raise ValueError('HSV bounds: H 0–179, S/V 0–255; S/V minimum must not exceed maximum.')
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    if a[0]<=b[0]:
        return cv2.inRange(hsv,a.astype(np.uint8),b.astype(np.uint8))
    # Hue wraps across red at the end of the hue circle.
    return cv2.bitwise_or(cv2.inRange(hsv,(int(a[0]),int(a[1]),int(a[2])),(179,int(b[1]),int(b[2]))),cv2.inRange(hsv,(0,int(a[1]),int(a[2])),(int(b[0]),int(b[1]),int(b[2]))))
