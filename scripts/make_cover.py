# -*- coding: utf-8 -*-
"""
固定封面模板 · 一键出图
风格：暖房间虚化背景 + 清晰实心白描边人物 + 黄白两行标题 + 双胶囊标签 + 白色副标题

用法：
  python make_cover.py <输入人像图> <输出png> <主标题> <副标题> [左标签] [右标签] [--face x,y,w,h]

主标题用 / 分行，第二行用 [[...]] 包裹会变白；不写 / 则单行。
--face 为原图坐标系的人脸框 x,y,w,h；不传则用 U2Net mask 自动估算（建议看图后手动校正）。

依赖：Python3.12 (D:/软件安装包/Python3.12.8/python.exe)，已装 cv2/numpy/onnxruntime。
模型：本目录 models/u2net.onnx（U2Net 人像分割）。
渲染：viral-cover skill 的 render_cover.py（C:/Users/jingx/.workbuddy/skills/viral-cover/scripts）。
"""
import cv2, numpy as np, onnxruntime as ort, os, sys, json, subprocess, tempfile

TPL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(TPL, 'models', 'u2net.onnx')
STYLE = os.path.join(TPL, 'styles', 'ad-revenue.json')
RENDER = r'C:/Users/jingx/.workbuddy/skills/viral-cover/scripts/render_cover.py'
PY312 = r'D:/软件安装包/Python3.12.8/python.exe'
W, H = 1080, 1440

def u2net_cut(img):
    """U2Net 抠图，返回 BGRA（含半透明发丝边缘）"""
    h, w = img.shape[:2]
    IN = 320
    rs = cv2.resize(img, (IN, IN), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(rs, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    rgb = (rgb - mean) / std
    inp = rgb.transpose(2, 0, 1)[None, ...].astype(np.float32)
    if not hasattr(u2net_cut, '_sess'):
        u2net_cut._sess = ort.InferenceSession(MODEL, providers=['CPUExecutionProvider'])
    sess = u2net_cut._sess
    out = sess.run(None, {sess.get_inputs()[0].name: inp})[0]
    pred = out[0, 0]
    pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
    mask = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)
    alpha = (mask * 255).astype(np.uint8)
    bgra = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = alpha
    return bgra, alpha

def build(img, main, sub, tag_l, tag_r, face_arg=None):
    cut, alpha = u2net_cut(img)
    ys, xs = np.where(alpha > 10)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    cut = cut[y0:y1, x0:x1]
    cw0 = cut.shape[1]  # 未 padding 的人物宽度，用于人脸框估算
    # 放大画布边界：原图人物两侧/底部贴边，若直接膨胀做描边，
    # 贴边处没有像素可扩，身体描边会消失。先补透明边再算描边。
    PAD = 56
    cut = cv2.copyMakeBorder(cut, PAD, PAD, PAD, PAD,
                             cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
    ch, cw = cut.shape[:2]

    # 可见人物本体宽度保持 760px，padding 只用来容纳描边
    scale0 = 760.0 / (cw - 2 * PAD)
    tw = round(cw * scale0)
    th = round(ch * scale0)
    person = cv2.resize(cut, (tw, th), interpolation=cv2.INTER_AREA)
    pa = person[:, :, 3].astype(np.float32)
    px = (W - tw) // 2
    py = 300 - round(PAD * scale0)  # 头顶仍在 y=300，整体不下移

    # 清晰实心白描边
    pa_bin = ((pa > 90).astype(np.uint8)) * 255
    filled = cv2.morphologyEx(pa_bin, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8), iterations=2)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))
    dil = cv2.dilate(filled, k, iterations=1)
    ring = cv2.subtract(dil, filled).astype(np.float32) / 255.0
    ring = cv2.GaussianBlur(ring, (0, 0), 1.2)
    shadow = cv2.GaussianBlur(dil, (0, 0), 10).astype(np.float32) / 255.0

    # 暖房间虚化背景（从输入图生成，cv2 用 BGR）
    bg = cv2.GaussianBlur(img, (0, 0), 70)
    bg = cv2.resize(bg, (W, H))
    bg = cv2.addWeighted(bg, 0.76, np.full_like(bg, [150, 205, 245]), 0.24, 0)
    bg = cv2.convertScaleAbs(bg, alpha=0.72)
    yy, xx = np.mgrid[0:H, 0:W]
    cx, cy = W / 2, H * 0.42
    dist = np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2)
    vig = np.clip(1 - dist * 0.3, 0.58, 1).astype(np.float32)
    bg = (bg.astype(np.float32) * vig[:, :, None]).astype(np.uint8)

    canvas = bg.astype(np.float32)
    X0, Y0 = max(0, px), max(0, py)
    X1, Y1 = min(W, px + tw), min(H, py + th)
    lx0, ly0 = X0 - px, Y0 - py
    lx1, ly1 = lx0 + (X1 - X0), ly0 + (Y1 - Y0)

    def blend(layer, a, strength=1.0):
        a = a[ly0:ly1, lx0:lx1] * strength
        if a.ndim == 2:
            a = a[:, :, None]
        roi = canvas[Y0:Y1, X0:X1]
        lay = layer[ly0:ly1, lx0:lx1] if layer.ndim == 3 else layer
        canvas[Y0:Y1, X0:X1] = lay * a + roi * (1 - a)

    blend(np.zeros((th, tw, 3), np.float32), shadow, 0.35)
    blend(np.full((th, tw, 3), 255, np.float32), ring, 1.0)
    blend(person[:, :, :3].astype(np.float32), pa / 255.0, 1.0)

    # 坐标换算：原图 -> 合成底图（含 padding 偏移）
    scale = tw / cw
    pad_x = PAD * scale
    pad_y = PAD * scale
    def map_pt(px_, py_):
        return round(px + pad_x + (px_ - x0) * scale), round(py + pad_y + (py_ - y0) * scale)

    # 头顶：mask 顶部（原图坐标）
    head_img = int(y0)
    head_canvas = round(py + pad_y + (head_img - y0) * scale)

    # 人脸框：原图坐标 -> 合成底图坐标
    if face_arg:
        fx, fy, fw, fh = [int(v) for v in face_arg.split(',')]
        fx1, fy1 = fx + fw, fy + fh
    else:
        # 估算：脸宽约人物宽 42%，位于头顶下方
        fw_img = cw0 * 0.42
        fh_img = fw_img * 1.15
        fx_img = x0 + (cw - fw_img) / 2
        fy_img = y0 + fh_img * 0.06
        fx, fy, fx1, fy1 = fx_img, fy_img, fx_img + fw_img, fy_img + fh_img
    axx, ayy = map_pt(fx, fy)
    bxx, byy = map_pt(fx1, fy1)
    face = [axx, ayy, bxx - axx, byy - ayy]

    analysis = {
        "w": W, "h": H,
        "headTop": head_canvas,
        "person": [px, head_canvas, px + tw, H],
        "face": face
    }
    return np.clip(canvas, 0, 255).astype(np.uint8), analysis

def main():
    if len(sys.argv) < 5:
        print(__doc__)
        sys.exit(1)
    src, out, main_t, sub = sys.argv[1:5]
    tag_l = sys.argv[5] if len(sys.argv) > 5 else '零基础'
    tag_r = sys.argv[6] if len(sys.argv) > 6 else '秒上手'
    face_arg = None
    if '--face' in sys.argv:
        i = sys.argv.index('--face')
        if i + 1 < len(sys.argv):
            face_arg = sys.argv[i + 1]
            tag_l = sys.argv[5] if len(sys.argv) > 5 else '零基础'
            tag_r = sys.argv[6] if len(sys.argv) > 6 else '秒上手'

    img = cv2.imdecode(np.fromfile(src, dtype=np.uint8), cv2.IMREAD_COLOR)
    print('输入图', img.shape[1], 'x', img.shape[0])
    canvas, analysis = build(img, main_t, sub, tag_l, tag_r, face_arg)

    work = tempfile.mkdtemp(prefix='cover_')
    base_img = os.path.join(work, 'bg.jpg')
    base_json = os.path.join(work, 'base.json')
    cv2.imencode('.jpg', canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(base_img)
    json.dump(analysis, open(base_json, 'w', encoding='utf-8'), ensure_ascii=False)

    # headTop 比例：渲染器按 headTop 比例定位，画布高 1440
    head_ratio = round(analysis['headTop'] / H, 4)
    spec = {
        "style": STYLE.replace('\\', '/'),
        "image": base_img.replace('\\', '/'),
        "analysis": base_json.replace('\\', '/'),
        "position": "center",
        "headTop": head_ratio,
        "scale": 1.0,
        "main": main_t,
        "sub": sub,
        "tags": [
            {"text": tag_l, "style": "pill-dark", "anchor": "left-mid"},
            {"text": tag_r, "style": "pill-dark", "anchor": "right-mid"}
        ],
        "out": os.path.abspath(out).replace('\\', '/'),
        "effect": {"type": "keyword", "color": "#FFFFFF"}
    }
    spec_path = os.path.join(work, 'spec.json')
    json.dump(spec, open(spec_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

    print('坐标 face=', analysis['face'], 'headTop=', analysis['headTop'])
    r = subprocess.run([PY312, RENDER, spec_path], capture_output=True, text=True)
    print(r.stdout[-800:])
    if r.returncode != 0:
        print('渲染失败', r.stderr[-800:])
        sys.exit(1)
    print('完成:', os.path.abspath(out))

if __name__ == '__main__':
    main()
