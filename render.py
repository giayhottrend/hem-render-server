import math, random, subprocess, sys, os
from PIL import Image, ImageDraw, ImageFont

W, H, FPS, DUR = 1280, 720, 24, 25.9
def _pick(*paths):
    for p in paths:
        if os.path.exists(p): return p
    return paths[0]
BOLD = _pick("/system/fonts/DroidSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
REG = _pick("/system/fonts/DroidSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
def font(s, b=True): return ImageFont.truetype(BOLD if b else REG, s)
def clamp(x, a, b): return max(a, min(b, x))
def lerp(a, b, t): return a + (b - a) * t
def smooth(a, b, x):
    t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

LIGHT = (-0.35, 0.75, -0.55)
_ll = math.sqrt(sum(c * c for c in LIGHT)); LIGHT = tuple(c / _ll for c in LIGHT)
FOCAL = 620.0

def sub(a, b): return (a[0]-b[0], a[1]-b[1], a[2]-b[2])
def cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def dot(a, b): return sum(x*y for x, y in zip(a, b))

def shade(col, pts, abs_light=False):
    n = cross(sub(pts[1], pts[0]), sub(pts[2], pts[0]))
    ln = math.sqrt(sum(c*c for c in n)) or 1.0
    n = tuple(c/ln for c in n)
    d = dot(n, LIGHT)
    if abs_light: d = abs(d)
    f = clamp(0.68 + 0.45 * d, 0.55, 1.2)
    return tuple(int(clamp(c*f, 0, 255)) for c in col)

def box(faces, cx, cy, cz, sx, sy, sz, col, abs_light=False):
    x0, x1, y0, y1, z0, z1 = cx-sx/2, cx+sx/2, cy-sy/2, cy+sy/2, cz-sz/2, cz+sz/2
    c = [(x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0),(x0,y0,z1),(x1,y0,z1),(x1,y1,z1),(x0,y1,z1)]
    quads = [(0,1,2,3),(5,4,7,6),(4,0,3,7),(1,5,6,2),(3,2,6,7),(4,5,1,0)]
    for q in quads:
        faces.append(([c[i] for i in q], col, abs_light))

def prism_roof(faces, cx, ybase, cz, sx, sz, rh, col):
    x0, x1, z0, z1 = cx-sx/2, cx+sx/2, cz-sz/2, cz+sz/2
    A=(x0,ybase,z0); B=(x1,ybase,z0); C=(x1,ybase+rh,cz); D=(x0,ybase+rh,cz); E=(x1,ybase,z1); G=(x0,ybase,z1)
    faces.append(([A,B,C,D], col, False))
    faces.append(([E,G,D,C], col, False))
    faces.append(([A,D,G], tuple(int(c*0.85) for c in col), False))
    faces.append(([B,E,C], tuple(int(c*0.85) for c in col), False))

def sphere(faces, cx, cy, cz, rx, ry, rz, col, seg=7, rings=5):
    pts = {}
    for i in range(rings+1):
        phi = math.pi * i / rings
        for j in range(seg):
            th = 2*math.pi*j/seg
            pts[(i,j)] = (cx+rx*math.sin(phi)*math.cos(th), cy+ry*math.cos(phi), cz+rz*math.sin(phi)*math.sin(th))
    for i in range(rings):
        for j in range(seg):
            j2 = (j+1) % seg
            faces.append(([pts[(i,j)], pts[(i,j2)], pts[(i+1,j2)], pts[(i+1,j)]], col, True))

def quad(faces, pts, col, abs_light=False):
    faces.append((pts, col, abs_light))

# ---------- static scene ----------
def build_static():
    F = []
    sand=(184,158,122); walk=(236,222,190)
    quad(F, [(-6,0,-8),(34,0,-8),(34,0,8),(-6,0,8)], sand)          # đường
    quad(F, [(-6,0.02,-5.2),(34,0.02,-5.2),(34,0.02,-2.6),(-6,0.02,-2.6)], walk)  # vỉa hè sau
    quad(F, [(-6,0.02,2.6),(34,0.02,2.6),(34,0.02,5.2),(-6,0.02,5.2)], walk)      # vỉa hè trước
    houses = [(-1,(243,200,160)),(5,(250,235,200)),(11,(190,227,200)),(17,(250,205,205)),(23,(200,220,245))]
    for hx, col in houses:
        h = 3.6
        box(F, hx, h/2, -6.4, 4.8, h, 2.6, col)
        prism_roof(F, hx, h, -6.4, 5.4, 3.4, 1.25, (196,96,64))
        for wx in (-1.3, 1.3):
            box(F, hx+wx, 2.3, -5.05, 1.0, 1.25, 0.12, (30,70,90))
            box(F, hx+wx, 2.3, -4.97, 0.12, 1.25, 0.06, (245,245,240))
        box(F, hx, 1.05, -5.05, 1.1, 2.1, 0.12, (110,70,45))
    # nhà phía trước (tiền cảnh 2 bên, cửa sổ quay vào lòng đường)
    for hx, col in [(2,(230,180,150)),(8,(245,215,170)),(14,(255,205,205)),(20,(170,205,220))]:
        box(F, hx, 2.0, 6.3, 4.2, 4.0, 2.4, col)
        prism_roof(F, hx, 4.0, 6.3, 4.8, 3.2, 1.1, (180,85,60))
        for wx in (-1.2, 1.2):
            box(F, hx+wx, 2.5, 5.05, 0.95, 1.2, 0.12, (30,70,90))
    # cổng hoa giấy nhà thứ 2 (màu teal như mẫu)
    gx = 5
    for px in (gx-1.15, gx+1.15):
        box(F, px, 1.35, -4.55, 0.28, 2.7, 0.28, (45,150,165))
    box(F, gx, 2.72, -4.55, 2.6, 0.24, 0.28, (45,150,165))
    for i in range(7):
        box(F, gx-0.9+i*0.3, 1.3, -4.55, 0.09, 2.3, 0.09, (45,160,175))
    # bụi hoa giấy + cây xanh
    for (bx, bz, s) in [(1.8,-3.9,1.0),(8.2,-3.9,0.9),(13.8,-3.9,1.1),(20.0,-3.9,0.9),(-3.4,-3.9,0.8)]:
        sphere(F, bx, 0.75*s, bz, 1.05*s, 0.8*s, 0.8*s, (74,140,70))
        sphere(F, bx-0.3, 1.25*s, bz+0.2, 0.7*s, 0.55*s, 0.55*s, (228,60,130))
        sphere(F, bx+0.45, 1.1*s, bz-0.1, 0.6*s, 0.5*s, 0.5*s, (240,95,165))
    # dây phơi áo
    for (lx, col) in [(7.6,(250,250,250)),(8.4,(140,190,240)),(9.2,(250,180,200))]:
        box(F, lx, 3.05+0.06*math.sin(lx*3), -4.7, 0.62, 0.85, 0.06, col)
    return F

STATIC = build_static()

def dog_faces(F, t):
    # chó đi ngang qua đường, luôn ở trước camera 6.5m -> đứng giữa khung hình
    camx = -1.5 + 0.55*t
    x = camx + 6.5; z = -3.0 + 6.0*smooth(1, 15, t); ph = t*7.0
    brown=(150,95,58); shirt=(198,80,55); dark=(95,58,35)
    box(F, x, 0.72, z, 0.52, 0.6, 1.15, shirt)                       # thân áo đỏ (dài theo hướng đi +Z)
    box(F, x, 1.12, z+0.75, 0.5, 0.48, 0.5, brown)                   # đầu
    box(F, x, 1.02, z+1.12, 0.36, 0.26, 0.34, (190,140,95))          # mõm
    box(F, x, 1.08, z+1.32, 0.18, 0.14, 0.12, (30,30,35))            # mũi
    box(F, x, 1.02, z+0.48, 0.58, 0.56, 0.16, (45,150,165))          # vòng cổ
    for sgn in (-1,1):
        box(F, x+sgn*0.28, 1.3+math.sin(ph*2)*0.05, z+0.68, 0.1, 0.4, 0.18, dark)  # tai
    for (lz, lx, off) in [(0.4,0.16,0),(0.4,-0.16,math.pi),(-0.4,0.16,math.pi),(-0.4,-0.16,0)]:
        box(F, x+lx, 0.3, z+lz+math.sin(ph+off)*0.15, 0.18, 0.6, 0.18, brown)      # chân đi bộ
    box(F, x+math.sin(t*9)*0.1, 0.95, z-0.68, 0.13, 0.13, 0.4, brown)  # đuôi vẫy

def duck_faces(F, t):
    # vịt đi ngang ngược chiều, xuất hiện nửa sau video
    camx = -1.5 + 0.55*t
    x = camx + 9.5; z = 3.0 - 5.5*smooth(12, 24, t); ph = t*8.0
    white=(248,248,245); wing=(228,230,222); orange=(245,150,30)
    sphere(F, x, 0.52+abs(math.sin(ph))*0.05, z, 0.5, 0.4, 0.52, white, seg=8, rings=6)
    sphere(F, x, 0.95, z-0.55, 0.29, 0.29, 0.28, white, seg=8, rings=6)
    quad(F, [(x-0.13,0.9,z-0.8),(x,0.86,z-1.12),(x+0.13,0.9,z-0.8),(x,0.98,z-0.8)], orange)
    box(F, x, 0.68, z+0.58, 0.2, 0.14, 0.34, wing)
    for sgn in (-1,1):
        box(F, x+sgn*0.42, 0.55+math.sin(ph+(0 if sgn>0 else math.pi))*0.09, z+0.02, 0.1, 0.28, 0.55, wing)
    for sgn, off in [(1,0),(-1,math.pi)]:
        box(F, x+sgn*0.14, 0.06, z+math.sin(ph+off)*0.16, 0.18, 0.08, 0.34, orange)

# hoa giấy rơi (điểm 3D)
rng = random.Random(3)
PETALS3D = [(rng.uniform(-2,34), rng.uniform(0,5), rng.uniform(-4.5,4.5), rng.uniform(0.6,1.4)) for _ in range(50)]

CAPS = [(0.0,"Camera chạy bằng cơm, xóm tui lên sóng!"),
        (0.27,"Hẻm cà tưng hôm nay có gì vui nào?"),
        (0.55,"Hoa giấy nở rực, nắng vàng qua kẽ lá"),
        (0.80,"Ở hẻm nhỏ này, mỗi ngày đều có chuyện để cười")]

# nền trời gradient vẽ 1 lần
BG = Image.new("RGB", (W,H))
_bd = ImageDraw.Draw(BG)
for y in range(H):
    k = y/H
    c = tuple(int(lerp(a,b,k)) for a,b in zip((135,200,240),(250,225,180)))
    _bd.line([(0,y),(W,y)], fill=c)

def frame(t):
    camx = -1.5 + 0.55*t
    cam = (camx, 2.3, 0.0)
    faces = list(STATIC)
    dog_faces(faces, t); duck_faces(faces, t)
    def proj(p):
        dx = p[0]-cam[0]
        if dx < 0.4: return None
        return (W/2 + (p[2]-cam[2])/dx*FOCAL, H*0.58 - (p[1]-cam[1])/dx*FOCAL, dx)
    draw_faces = []
    for pts, col, al in faces:
        pp = [proj(p) for p in pts]
        if any(v is None for v in pp): continue
        depth = sum(v[2] for v in pp)/len(pp)
        draw_faces.append((depth, pp, shade(col, pts, al)))
    draw_faces.sort(key=lambda e: -e[0])
    img = BG.copy(); d = ImageDraw.Draw(img, "RGBA")
    for _, pp, col in draw_faces:
        d.polygon([(v[0],v[1]) for v in pp], fill=col+(255,))
    # mặt trời (điểm xa)
    sun = proj((camx+40, 11, -14))
    if sun:
        r = 46
        d.ellipse([sun[0]-r, sun[1]-r, sun[0]+r, sun[1]+r], fill=(255,220,120,255))
    # hoa rơi
    for (px, py0, pz, sp) in PETALS3D:
        y = 5.0 - ((py0 + t*sp*0.55) % 5.2)
        v = proj((px + math.sin(t*1.5+px)*0.2, y, pz))
        if v:
            r = clamp(26/v[2], 2, 9)
            d.ellipse([v[0]-r, v[1]-r*0.6, v[0]+r, v[1]+r*0.6], fill=(236,72,153,235))
    # badge + phụ đề + progress (giữ nguyên mẫu hem)
    d.rounded_rectangle([24,22,380,86], radius=18, fill=(190,24,93,240), outline=(255,255,255,255), width=3)
    d.text((44,36), "HẺM CÀ TƯNG", font=font(36), fill=(255,255,255,255))
    d.text((26,94), "Camera chạy bằng cơm", font=font(24), fill=(0,0,0,170))
    d.text((28,96), "Camera chạy bằng cơm", font=font(24), fill=(255,255,255,255))
    cap = CAPS[0][1]
    for s, txt in CAPS:
        if t/DUR >= s: cap = txt
    f = font(32); tw = d.textlength(cap, font=f); bw = min(W-80, tw+48)
    d.rounded_rectangle([(W-bw)/2, 628, (W+bw)/2, 692], radius=20, fill=(2,6,23,220), outline=(236,72,153,220), width=3)
    d.text((W/2,660), cap, font=f, fill=(255,255,255,255), anchor="mm")
    d.rectangle([0,H-6,W,H], fill=(51,65,85,255))
    d.rectangle([0,H-6,W*clamp(t/DUR,0,1),H], fill=(236,72,153,255))
    return img

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "preview":
        for tt in [1.0, 8.0, 16.0, 24.0]:
            p = f"/data/user/0/ai.antigem/files/usr/tmp/hem3d_preview_{int(tt)}.jpg"
            frame(tt).convert("RGB").save(p, quality=88); print(p)
    else:
        cmd = ["ffmpeg","-y","-hide_banner","-loglevel","error",
               "-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r",str(FPS),"-i","pipe:0",
               "-map","0:v","-pix_fmt","yuv420p","-c:v","libx264","-preset","veryfast","-crf","20",
               "output/video.mp4"]
        import os; os.makedirs('output', exist_ok=True)
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        n = int(DUR*FPS)
        for i in range(n):
            proc.stdin.write(frame(i/FPS).convert("RGB").tobytes())
            if i % 150 == 0: print(f"frame {i}/{n}", flush=True)
        proc.stdin.close(); proc.wait(); print("DONE rc=", proc.returncode)