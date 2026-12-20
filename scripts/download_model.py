# -*- coding: utf-8 -*-
"""下载 U2Net 人像分割模型到 models/u2net.onnx，并校验 SHA256。

模型约 176MB，超过 GitHub 单文件 100MB 上限，故不随仓库分发，改用 ModelScope 下载。

用法：
  python scripts/download_model.py
可选：
  python scripts/download_model.py --url <备用地址> --out <输出路径>
"""
import os, sys, hashlib, argparse, urllib.request

URL = "https://www.modelscope.cn/api/v1/models/AI-ModelScope/u2net/repo?Revision=master&FilePath=u2net.onnx"
SHA256 = "8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "models", "u2net.onnx")


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=URL)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    out = args.out
    os.makedirs(os.path.dirname(out), exist_ok=True)

    if os.path.exists(out):
        got = sha256_of(out)
        if got == SHA256:
            print(f"模型已存在且校验通过：{out}")
            return
        print(f"已存在但校验不符（{got}），重新下载。")
        os.remove(out)

    print(f"从 ModelScope 下载模型（约 176MB）→ {out}")
    tmp = out + ".part"

    def progress(count, block_size, total_size):
        if total_size > 0:
            pct = min(100, count * block_size * 100 // total_size)
            print(f"\r下载中 {pct}%", end="", flush=True)

    try:
        urllib.request.urlretrieve(args.url, tmp, reporthook=progress)
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        print(f"\n下载失败：{e}")
        print("可手动下载后放到 models/u2net.onnx：")
        print(f"  {args.url}")
        sys.exit(1)

    print("\n下载完成，校验中……")
    got = sha256_of(tmp)
    if got != SHA256:
        os.remove(tmp)
        print(f"SHA256 不符：期望 {SHA256}，实际 {got}")
        sys.exit(1)
    os.rename(tmp, out)
    print(f"校验通过，模型就绪：{out}")


if __name__ == "__main__":
    main()
