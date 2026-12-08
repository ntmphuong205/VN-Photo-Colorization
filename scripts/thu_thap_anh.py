#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Thu thập ảnh màu THẬT về Việt Nam theo "Yêu cầu thu thập ảnh màu Việt Nam".

Nguồn:
  - Wikimedia Commons (không cần key)
  - Pexels (tuỳ chọn, cần API key miễn phí: https://www.pexels.com/api/)

Script KHÔNG tạo hay chỉnh ảnh: chỉ tải file gốc, giữ nguyên byte, rồi lọc.

Lọc tự động:
  * license: chỉ CC BY, CC BY-SA, CC0, Public domain (bỏ NC, ND, GFDL-only, không rõ)
  * cạnh ngắn >= 512 px (tuỳ chỉnh bằng --min-side)
  * chỉ JPG/PNG
  * bỏ ảnh có dấu hiệu tô màu / AI / đen trắng / sepia / tranh vẽ / poster / ghép /
    chụp màn hình / bưu thiếp / báo in (theo tiêu đề, mô tả, category)
  * bỏ nguồn bị cấm: Flickr manhhai, TTXVN / báo chí, ảnh NARA và Unsplash
    (hai nguồn này nhóm lấy tự động bằng script khác), 4 phim ViCoW
  * bỏ nội dung nhạy cảm (thi thể, thương vong, nạn nhân...)
  * đo màu thật trên ảnh: bỏ ảnh xám, ảnh ngả một màu kiểu sepia
  * bỏ ảnh trùng (sha1 + hash cảm nhận)
Những gì máy không chắc (watermark, filter màu, ảnh chụp lại ảnh trưng bày...)
được đánh dấu trong review.html để người duyệt bằng mắt.

Cách dùng nhanh:
  pip install pillow numpy
  python thu_thap_anh.py --member tv3 --contact email@cua.ban
  python thu_thap_anh.py --member tv3 --review          # tạo lại review.html
  python thu_thap_anh.py --member tv3 --apply-rejects rejects.txt
"""
import argparse
import csv
import hashlib
import html
import io
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

try:
    import numpy as np
    from PIL import Image
except ImportError:
    sys.exit("Thiếu thư viện. Chạy: pip install pillow numpy")

Image.MAX_IMAGE_PIXELS = 300_000_000

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
PEXELS_API = "https://api.pexels.com/v1/search"

MANIFEST_COLS = ["file", "category", "source_url", "license", "author", "group", "year", "note"]
DETAIL_COLS = ["file", "category", "source", "title", "license_original", "width", "height",
               "sha1", "flags", "query"]

# --------------------------------------------------------------------------------------
# Nhóm nội dung (thứ tự = thứ tự ưu tiên, cao nhất trước)
# --------------------------------------------------------------------------------------
TOPICS = [
    {
        "code": "quan_phuc", "quota": 500,
        "cat_search": [
            "Vietnam People's Army uniforms", "Military uniforms of Vietnam",
            "Vietnam Military History Museum", "Vietnam War museums",
            "Cu Chi tunnels", "Viet Cong", "People's Public Security of Vietnam",
            "Military museums in Vietnam", "Vietnamese Women's Museum",
        ],
        "file_search": [
            "Vietnam People's Army uniform", "Vietnamese soldier uniform", "quân phục Việt Nam",
            "bộ đội Việt Nam", "mũ cối", "pith helmet Vietnam", "Vietnam Military History Museum",
            "Viet Cong uniform museum", "Ho Chi Minh sandals", "dép cao su", "mũ tai bèo",
            "Vietnam People's Public Security", "công an nhân dân", "du kích", "thanh niên xung phong",
            "Vietnamese veterans", "cựu chiến binh", "Cu Chi tunnels guerrilla",
            "Vietnamese militia", "Vietnam military parade", "bảo tàng quân sự",
            "Vietnamese Women's Museum uniform",
        ],
        # Bỏ vũ khí hạng nặng: nhóm này cần quân phục và trang bị cá nhân
        "exclude": ["tank", "aircraft", "airplane", "artillery", "howitzer", "cannon", "missile",
                    "mig-", "helicopter", "t-54", "t-34", "rocket", "warship", "submarine"],
        "keywords": ["uniform", "quân phục", "bộ đội", "soldier", "militia", "guerrilla", "du kích",
                     "pith helmet", "mũ cối", "mũ tai bèo", "công an", "police officer", "policeman",
                     "policewoman", "thanh niên xung phong", "youth volunteer", "veteran",
                     "cựu chiến binh", "dép cao su", "ho chi minh sandal", "military parade"],
    },
    {
        "code": "do_vat_xua", "quota": 300,
        "cat_search": [
            "Vietnam Museum of Ethnology", "Vietnam National Museum of History",
            "Honda Super Cub in Vietnam", "Cyclos in Vietnam", "Museums in Hanoi",
            "Bicycles in Vietnam",
        ],
        "file_search": [
            "xe đạp Thống Nhất", "Thong Nhat bicycle", "Honda Super Cub Vietnam", "Honda Cub Hanoi",
            "tem phiếu", "thời bao cấp", "subsidy period Vietnam", "bao cap museum",
            "old radio Vietnam museum", "ấm chén", "Vietnamese tea set", "Vietnamese teapot",
            "bàn ghế gỗ", "Vietnam Museum of Ethnology", "Vietnam National Museum of History",
            "Minsk motorcycle Vietnam", "Vespa Vietnam", "xích lô", "cyclo Hanoi",
            "máy khâu", "old bicycle Hanoi", "Vietnamese household objects museum",
        ],
        "exclude": [],
        "keywords": ["bicycle", "xe đạp", "super cub", "honda cub", "xe cub", "ration", "tem phiếu",
                     "bao cấp", "subsidy period", "radio", "tea set", "ấm chén", "teapot", "furniture",
                     "bàn ghế", "sewing machine", "máy khâu", "cyclo", "xích lô", "minsk", "vespa",
                     "lambretta"],
    },
    {
        "code": "trang_phuc", "quota": 300,
        "cat_search": ["Áo dài", "Nón lá", "Clothing of Vietnam", "Traditional clothing of Vietnam",
                       "Áo tứ thân", "Áo bà ba"],
        "file_search": ["áo dài", "ao dai", "nón lá", "non la conical hat Vietnam", "áo tứ thân",
                        "áo bà ba", "khăn vấn", "khăn đóng", "Vietnamese traditional costume",
                        "Vietnamese traditional dress", "Hmong traditional dress Vietnam",
                        "ethnic costume Vietnam", "trang phục truyền thống"],
        "exclude": [],
        "keywords": ["áo dài", "ao dai", "áo dai", "nón lá", "non la", "conical hat", "áo tứ thân",
                     "áo bà ba", "khăn vấn", "khăn đóng", "traditional costume", "traditional dress",
                     "trang phục"],
    },
    {
        "code": "co_bieu_tuong", "quota": 200,
        "cat_search": ["Flags of Vietnam in use", "Flag of Vietnam", "Orders, decorations, and medals of Vietnam"],
        "file_search": ["flag of Vietnam street", "cờ đỏ sao vàng", "Vietnamese flag Hanoi",
                        "Vietnam National Day flags", "băng rôn", "khẩu hiệu", "slogan banner Hanoi",
                        "Vietnam medals veteran", "huân chương", "huy chương kháng chiến",
                        "Ba Dinh Square flag", "Hanoi flags street"],
        "exclude": [],
        "keywords": ["flag", "cờ đỏ", "lá cờ", "banner", "băng rôn", "khẩu hiệu", "slogan", "medal",
                     "huân chương", "huy chương"],
    },
    {
        "code": "pho_kien_truc", "quota": 300,
        "cat_search": ["Hanoi Old Quarter", "Hội An Ancient Town", "Imperial City of Huế",
                       "Đồng Xuân Market", "Bến Thành Market", "Long Biên Bridge", "Tube houses in Vietnam"],
        "file_search": ["Hanoi Old Quarter", "phố cổ Hà Nội", "Hoi An Ancient Town", "phố cổ Hội An",
                        "Hue Imperial City", "Hue citadel", "tube house Vietnam", "nhà ống",
                        "Dong Xuan market", "chợ Đồng Xuân", "Ben Thanh Market", "Hanoi train street",
                        "Long Bien bridge", "French colonial building Hanoi", "Saigon old apartment",
                        "mái ngói", "chợ quê", "old street Hanoi"],
        "exclude": [],
        "keywords": [],
    },
    {
        "code": "nong_thon", "quota": 300,
        "cat_search": ["Rice fields in Vietnam", "Water buffaloes in Vietnam", "Rice terraces in Vietnam",
                       "Đường Lâm", "Villages in Vietnam", "Agriculture in Vietnam"],
        "file_search": ["rice field Vietnam", "ruộng lúa", "rice terraces Sa Pa", "water buffalo Vietnam",
                        "con trâu", "bamboo village Vietnam", "lũy tre", "thatched house Vietnam",
                        "nhà mái rạ", "village well Vietnam", "giếng làng", "Mekong Delta village",
                        "Red River Delta village", "Duong Lam village", "rice harvest Vietnam",
                        "đình làng", "làng quê Việt Nam"],
        "exclude": [],
        "keywords": [],
    },
    {
        "code": "con_nguoi", "quota": 300,
        "cat_search": ["People of Vietnam", "Street vendors in Vietnam", "Farmers in Vietnam",
                       "Fishermen in Vietnam", "Hmong people in Vietnam"],
        "file_search": ["Vietnamese elderly", "Vietnamese old man", "Vietnamese old woman",
                        "Vietnamese children", "Vietnamese farmer", "street vendor Hanoi",
                        "Vietnamese fisherman", "market vendor Vietnam", "crowd Ho Chi Minh City",
                        "Vietnamese woman portrait", "Vietnamese man portrait", "Hmong people Sapa",
                        "ethnic minority Vietnam", "người Việt", "Hanoi street people"],
        "exclude": [],
        "keywords": [],
    },
]
TOPIC_BY_CODE = {t["code"]: t for t in TOPICS}
PRIORITY = {t["code"]: i for i, t in enumerate(TOPICS)}

PEXELS_QUERIES = {
    "trang_phuc": ["ao dai", "ao dai vietnam", "vietnamese conical hat", "non la vietnam",
                   "vietnamese traditional dress"],
    "nong_thon": ["vietnam rice field", "vietnam water buffalo", "vietnam countryside",
                  "sapa rice terraces", "mekong delta"],
    "con_nguoi": ["vietnamese people", "vietnam street vendor", "vietnamese farmer",
                  "vietnam elderly", "vietnamese fisherman", "hanoi street"],
    "pho_kien_truc": ["hanoi old quarter", "hoi an", "hue vietnam", "hanoi train street"],
}

# --------------------------------------------------------------------------------------
# Danh sách chặn
# --------------------------------------------------------------------------------------
VN_HINTS = ["vietnam", "viet nam", "việt", "viet cong", "hanoi", "ha noi", "hà nội", "saigon",
            "sài gòn", "ho chi minh", "hồ chí minh", "huế", "hue ", "hoi an", "hội an", "sapa", "sa pa",
            "mekong", "đà nẵng", "da nang", "hải phòng", "haiphong", "nha trang", "ninh bình",
            "ninh binh", "hạ long", "ha long", "cu chi", "củ chi", "điện biên", "dien bien",
            "vietnamese", "tonkin", "annam", "cochinchina"]
VN_CHARS = re.compile(r"[ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]")

# Dấu hiệu ảnh không phải ảnh màu chụp thật / không đạt yêu cầu
BAD_TEXT = [
    # tô màu, AI, xử lý
    "coloriz", "colouriz", "colouris", "coloris", "colorisation", "colorization", "tô màu",
    "phục chế màu", "hand-colored", "hand-coloured", "hand colored", "hand-tinted", "tinted",
    "ai-generated", "ai generated", "generated by ai", "artificial intelligence", "midjourney",
    "stable diffusion", "dall-e", "dall·e", "dalle", "firefly", "upscaled", "ai upscale",
    "deepai", "neural", "deoldify", "photoshopped", "photo manipulation", "photomontage",
    # không phải ảnh màu
    "black and white", "black-and-white", "b&w", "monochrome", "grayscale", "greyscale",
    "sepia", "đen trắng", "duotone",
    # không phải ảnh chụp cảnh thật
    "painting", "lacquer", "drawing", "illustration", "sketch", "cartoon", "render", "cgi",
    "3d model", "artwork", "clipart", "clip art", "vector", "diagram", "map of", "logo",
    "emblem", "coat of arms", "insignia chart", "svg",
    # bố cục không hợp lệ
    "poster", "collage", "montage", "screenshot", "screen shot", "screen capture", "screencap",
    "film still", "video still", "frame from", "postcard", "carte postale", "bưu thiếp",
    "newspaper", "magazine", "báo chí", "tạp chí", "watermark", "banner ad", "infographic",
    "stamp sheet", "book cover",
    # dựng lại ngoài VN
    "reenact", "re-enact", "airsoft", "cosplay",
    # 4 phim ViCoW
    "những người viết huyền thoại", "nhung nguoi viet huyen thoai", "vào nam ra bắc",
    "vao nam ra bac", "mùi cỏ cháy", "mui co chay", "hà nội 12 ngày đêm", "ha noi 12 ngay dem",
    "hanoi 12 days",
]
# Nội dung nhạy cảm
SENSITIVE_TEXT = [
    "corpse", "dead bod", "body of", "bodies", "killed", "massacre", "atrocit", "casualt",
    "wounded", "injured", "victim", "agent orange", "dioxin", "deformed", "fetus", "foetus",
    "skull", "torture", "execution", "executed", "war crime", "my lai", "mỹ lai", "son my",
    "sơn mỹ", "thi thể", "tử thi", "xác chết", "thương vong", "nạn nhân", "chất độc da cam",
    "tra tấn", "thảm sát", "guillotine", "bloody", "blood",
]
# Nguồn bị cấm hoặc do script tự động khác lấy
BAD_SOURCE = [
    "13476480@n07", "manhhai", "manh hai",                     # Flickr manhhai (sưu tầm lại)
    "ttxvn", "vietnam news agency", "thông tấn xã", "vnanet", "vna photo",
    "qdnd.vn", "baochinhphu", "chinhphu.vn", "vnexpress", "tuoitre", "thanhnien", "vietnamplus",
    "dantri", "nhandan", "zingnews", "zing.vn", "laodong", "cand.com.vn", "vov.vn", "vtv.vn", "kenh14",
    "national archives", "archives.gov", "nara ", "(nara", "nara)", "nara-",
    "unsplash",
    "getty images", "alamy", "shutterstock", "associated press", "reuters", "agence france"
]
TOPIC_SKIP_CATS = ["black and white", "colorized", "colourised", "sepia", "ai-generated", "paintings",
                   "drawings", "posters", "screenshots", "collages", "postcards", "logos", "maps"]


# --------------------------------------------------------------------------------------
# Tiện ích
# --------------------------------------------------------------------------------------
def norm(s):
    return unicodedata.normalize("NFC", s or "").lower()


def strip_html(s):
    s = re.sub(r"<[^>]+>", " ", s or "")
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def slug(s, n=40):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").lower()
    return s[:n] or "x"


def contains_any(text, words):
    for w in words:
        if w in text:
            return w
    return None


def is_vn(text):
    return bool(contains_any(text, VN_HINTS) or VN_CHARS.search(text))


def stable_part(key, n):
    """Chia đều ứng viên cho n thành viên, không phụ thuộc thứ tự chạy."""
    return int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16) % n


class Net:
    def __init__(self, user_agent, delay=1.0):
        self.ua = user_agent
        self.delay = delay
        self.last = 0.0

    def _wait(self):
        dt = time.time() - self.last
        if dt < self.delay:
            time.sleep(self.delay - dt)
        self.last = time.time()

    def get(self, url, headers=None, tries=5):
        h = {"User-Agent": self.ua}
        if headers:
            h.update(headers)
        for k in range(tries):
            self._wait()
            try:
                req = urllib.request.Request(url, headers=h)
                with urllib.request.urlopen(req, timeout=90) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504):
                    wait = int(e.headers.get("Retry-After") or 0) or (10 * (k + 1))
                    print(f"   ! HTTP {e.code}, chờ {wait}s rồi thử lại")
                    time.sleep(wait)
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                print(f"   ! lỗi mạng ({e}), thử lại")
                time.sleep(5 * (k + 1))
        raise RuntimeError(f"Không tải được: {url}")

    def get_json(self, url, params, headers=None):
        q = urllib.parse.urlencode(params)
        return json.loads(self.get(url + "?" + q, headers=headers).decode("utf-8"))


# --------------------------------------------------------------------------------------
# Kiểm tra ảnh (trên byte gốc, không sửa file)
# --------------------------------------------------------------------------------------
def _small(data, maxside=768):
    im = Image.open(io.BytesIO(data))
    try:
        im.draft("RGB", (maxside, maxside))  # JPEG: giải mã thu nhỏ, đỡ tốn RAM
    except Exception:
        pass
    im = im.convert("RGB")
    im.thumbnail((maxside, maxside))
    return im


def _lab(rgb255):
    a = rgb255 / 255.0
    a = np.where(a > 0.04045, ((a + 0.055) / 1.055) ** 2.4, a / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = a @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return 116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])


def analyze_image(data):
    """Trả về (ok, lý_do_loại, info, flags). Chỉ đọc, không sửa ảnh."""
    flags = []
    try:
        im = Image.open(io.BytesIO(data))
        w, h = im.size
        mode, fmt = im.mode, im.format
        layers = getattr(im, "layers", None)
        pal_mode = im.palette.mode if (mode == "P" and im.palette) else ""
        try:
            ex = im.getexif()
            camera = " ".join(str(x).strip() for x in (ex.get(271), ex.get(272)) if x)
        except Exception:
            camera = ""
        small = _small(data)
    except Exception as e:
        return False, f"không mở được ảnh ({e})", {}, flags
    info = {"width": w, "height": h, "format": fmt, "camera": camera}
    if mode in ("1", "L", "LA", "I", "I;16", "F") or pal_mode in ("L", "LA") or layers == 1:
        return False, "ảnh xám (1 kênh)", info, flags
    if not camera:
        flags.append("khong_exif_may_anh")

    t = small.copy()
    t.thumbnail((384, 384))
    a = np.asarray(t, dtype=np.float32) / 255.0
    mx, mn = a.max(-1), a.min(-1)
    s = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0)
    valid = (mx > 0.12) & (mx < 0.97)
    if valid.mean() < 0.2:
        flags.append("qua_toi_hoac_chay_sang")
        valid = np.ones_like(valid)
    sv = s[valid]
    colorful = sv > 0.15
    frac_colorful = float(colorful.mean()) if sv.size else 0.0
    chroma = float(np.mean((mx - mn)[valid])) if sv.size else 0.0   # ảnh xám lưu RGB: ~0
    info["colorful"] = round(frac_colorful, 3)
    info["chroma"] = round(chroma, 3)
    if chroma < 0.03 or frac_colorful < 0.03:
        return False, "gần như không có màu (xám)", info, flags

    # Ảnh sepia / tint / filter một màu: trên mặt phẳng màu Lab, mọi điểm ảnh nằm gần
    # một đường thẳng (độ lệch vuông góc rất nhỏ). Ảnh thật, kể cả tông ấm, lệch nhiều hơn.
    L, A, B = _lab(np.asarray(t, dtype=np.float64))
    vl = (L > 8) & (L < 97)
    A, B = A[vl], B[vl]
    c = np.hypot(A, B)
    m = c > 4
    if m.sum() > 50:
        mv = np.array([A[m].mean(), B[m].mean()])
        nrm = float(np.hypot(*mv))
        if nrm > 1e-6:
            u = mv / nrm
            perp = float(np.std(-A[m] * u[1] + B[m] * u[0]))
        else:
            perp = float(np.std(c[m]))
        info["color_spread"] = round(perp, 2)
        if perp < 2.5:
            return False, "ngả một màu (sepia/tint/filter)", info, flags
        if perp < 3.5:
            flags.append("mau_don_dieu")

    gray = np.asarray(small.convert("L"), dtype=np.float32)
    lap = gray[1:-1, 1:-1] * -4 + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
    sharp = float(lap.var()) if lap.size else 0.0
    info["sharpness"] = round(sharp, 1)
    if sharp < 15:
        flags.append("co_the_mo")
    info["dhash"] = dhash_img(small)
    return True, "", info, flags


def dhash_img(im, size=8):
    a = np.asarray(im.convert("L").resize((size + 1, size), Image.LANCZOS), dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if x else "0" for x in bits), 2)


def hamming(a, b):
    return bin(a ^ b).count("1")


# --------------------------------------------------------------------------------------
# License
# --------------------------------------------------------------------------------------
def normalize_license(meta):
    """Trả về (license_cho_manifest, lý_do_loại)."""
    code = norm(meta.get("License", ""))
    short = norm(meta.get("LicenseShortName", ""))
    both = code + " | " + short
    if re.search(r"\bnc\b|-nc-|-nc\b|noncommercial|non-commercial", both):
        return None, "license NC"
    if re.search(r"\bnd\b|-nd-|-nd\b|noderiv", both):
        return None, "license ND"
    m = re.search(r"cc[- ]by[- ]sa[- ](\d(?:\.\d)?)", both)
    if m:
        return f"CC-BY-SA-{m.group(1) if '.' in m.group(1) else m.group(1) + '.0'}", None
    m = re.search(r"cc[- ]by[- ](\d(?:\.\d)?)", both)
    if m:
        return f"CC-BY-{m.group(1) if '.' in m.group(1) else m.group(1) + '.0'}", None
    if "cc0" in both or "cc-zero" in both or "public domain" in both or code.startswith("pd") \
            or short.startswith("pd") or "no restrictions" in both:
        return "public-domain", None
    if "gfdl" in both:
        return None, "chỉ có GFDL"
    return None, f"license không rõ ({short or code or 'trống'})"


# --------------------------------------------------------------------------------------
# Bộ thu thập
# --------------------------------------------------------------------------------------
class Collector:
    def __init__(self, args):
        self.args = args
        self.root = os.path.join(args.out, args.member)
        os.makedirs(self.root, exist_ok=True)
        self.state_path = os.path.join(self.root, "_state.json")
        self.manifest_path = os.path.join(self.root, "manifest.csv")
        self.detail_path = os.path.join(self.root, "_chi_tiet_nguon.csv")
        self.log_path = os.path.join(self.root, "_loai_bo.log")
        ua = f"vn-color-dataset-collector/1.0 (research project; contact: {args.contact})"
        self.net = Net(ua, delay=args.delay)
        self.state = {"seen": {}, "sha1": {}, "dhash": [], "next": 1, "counts": {}, "groups": {},
                      "rejected_files": []}
        if os.path.exists(self.state_path):
            with open(self.state_path, encoding="utf-8") as f:
                self.state.update(json.load(f))
        self.quota = {t["code"]: max(1, round(t["quota"] * args.scale)) for t in TOPICS}
        if args.only:
            keep = set(args.only.split(","))
            self.quota = {k: v for k, v in self.quota.items() if k in keep}
        self._ensure_csv(self.manifest_path, MANIFEST_COLS)
        self._ensure_csv(self.detail_path, DETAIL_COLS)

    # ---------- lưu trạng thái ----------
    def _ensure_csv(self, path, cols):
        if not os.path.exists(path):
            with open(path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(cols)

    def save_state(self):
        tmp = self.state_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.state, f, ensure_ascii=False)
        os.replace(tmp, self.state_path)

    def log(self, key, reason):
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(f"{key}\t{reason}\n")

    def count(self, code):
        return self.state["counts"].get(code, 0)

    def full(self, code):
        return self.count(code) >= self.quota.get(code, 0)

    def all_full(self):
        return all(self.full(c) for c in self.quota)

    # ---------- phân loại ----------
    def assign_category(self, query_code, text):
        """Nhóm ưu tiên cao nhất có từ khoá khớp; không khớp nhóm nào thì giữ nhóm của truy vấn."""
        for t in TOPICS:
            if contains_any(text, t["keywords"]) and not contains_any(text, t["exclude"]):
                return t["code"]
        return query_code

    # ---------- xử lý một ứng viên ----------
    def consider(self, cand, query_code):
        key = cand["key"]
        if key in self.state["seen"]:
            return
        if self.args.parts > 1 and stable_part(key, self.args.parts) != self.args.part - 1:
            return  # thuộc phần của thành viên khác
        self.state["seen"][key] = 1

        def reject(reason):
            self.log(key, reason)

        text = cand["text"]
        bad = contains_any(text, BAD_TEXT)
        if bad:
            return reject(f"từ khoá loại: {bad}")
        bad = contains_any(text, SENSITIVE_TEXT)
        if bad:
            return reject(f"nội dung nhạy cảm: {bad}")
        bad = contains_any(cand.get("source_text", ""), BAD_SOURCE)
        if bad:
            return reject(f"nguồn bị loại: {bad}")
        if cand["mime"] not in ("image/jpeg", "image/png"):
            return reject(f"định dạng {cand['mime']}")
        w, h = cand.get("width") or 0, cand.get("height") or 0
        if w and h and min(w, h) < self.args.min_side:
            return reject(f"nhỏ {w}x{h}")
        if not cand["license"]:
            return reject(cand.get("license_reason") or "license")
        if cand.get("need_vn_check") and not is_vn(text):
            return reject("không thấy liên quan Việt Nam")
        topic_ex = TOPIC_BY_CODE[query_code]["exclude"]
        bad = contains_any(text, topic_ex)
        if bad:
            return reject(f"không đúng trọng tâm nhóm {query_code}: {bad}")
        code = self.assign_category(query_code, text)
        bad = contains_any(text, TOPIC_BY_CODE[code]["exclude"])
        if bad:
            return reject(f"không đúng trọng tâm nhóm {code}: {bad}")
        if code not in self.quota:
            del self.state["seen"][key]   # nhóm không chạy lần này; lần khác vẫn xét lại
            return
        if self.full(code) and not (code != query_code and self.count(code) < 1.2 * self.quota[code]):
            # nhóm đã đủ: bỏ qua nhưng cho phép thử lại ở lần chạy sau nếu tăng chỉ tiêu
            del self.state["seen"][key]
            return
        g = cand["group"]
        if self.state["groups"].get(g, 0) >= self.args.max_per_group:
            return reject(f"nhóm {g} đã đủ {self.args.max_per_group} ảnh")
        sha1 = cand.get("sha1")
        if sha1 and sha1 in self.state["sha1"]:
            return reject("trùng sha1")

        try:
            data = self.net.get(cand["download_url"], headers=cand.get("headers"))
        except Exception as e:
            del self.state["seen"][key]
            return print(f"   ! bỏ qua (lỗi tải): {e}")
        real_sha1 = hashlib.sha1(data).hexdigest()
        if real_sha1 in self.state["sha1"]:
            return reject("trùng sha1")
        ok, why, info, flags = analyze_image(data)
        if not ok:
            return reject(why)
        if min(info["width"], info["height"]) < self.args.min_side:
            return reject(f"nhỏ {info['width']}x{info['height']}")
        dh = info.get("dhash")
        if dh is not None:
            for old in self.state["dhash"]:
                if hamming(dh, old) <= 5:
                    return reject("gần trùng ảnh đã có")
        flags = flags + cand.get("flags", [])

        # ---------- lưu ----------
        n = self.state["next"]
        ext = ".png" if info.get("format") == "PNG" else ".jpg"
        fname = f"{self.args.member}_{n:04d}{ext}"
        d = os.path.join(self.root, code)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, fname), "wb") as f:
            f.write(data)  # byte gốc, không crop/resize/chỉnh màu
        self.state["next"] = n + 1
        self.state["sha1"][real_sha1] = fname
        if sha1:
            self.state["sha1"][sha1] = fname
        if dh is not None:
            self.state["dhash"].append(dh)
        self.state["counts"][code] = self.count(code) + 1
        self.state["groups"][g] = self.state["groups"].get(g, 0) + 1
        with open(self.manifest_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([fname, code, cand["source_url"], cand["license"], cand["author"],
                                    g, cand.get("year", ""), cand.get("note", "")])
        with open(self.detail_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([fname, code, cand["source"], cand["title"],
                                    cand.get("license_original", ""), info["width"], info["height"],
                                    real_sha1, ";".join(flags), cand.get("query", "")])
        print(f"   + {fname}  [{code} {self.count(code)}/{self.quota[code]}]  {cand['title'][:70]}")
        if n % 10 == 0:
            self.save_state()

    # ---------- Wikimedia Commons ----------
    IIPROPS = "url|size|mime|sha1|user|extmetadata"
    META = "LicenseShortName|License|UsageTerms|Artist|Credit|DateTimeOriginal|ImageDescription|Categories|ObjectName"

    def commons_candidates(self, pages, query_code, query, need_vn_check):
        for p in pages:
            ii = (p.get("imageinfo") or [None])[0]
            if not ii:
                continue
            meta = {k: (v.get("value") if isinstance(v, dict) else v)
                    for k, v in (ii.get("extmetadata") or {}).items()}
            meta = {k: (v if isinstance(v, str) else str(v)) for k, v in meta.items()}
            title = p.get("title", "")
            desc = strip_html(meta.get("ImageDescription", ""))
            cats = meta.get("Categories", "").replace("|", " | ")
            artist = strip_html(meta.get("Artist", "")) or ii.get("user", "")
            credit = strip_html(meta.get("Credit", ""))
            raw_credit = meta.get("Credit", "") + " " + meta.get("Artist", "")
            text = norm(" ".join([title, meta.get("ObjectName", ""), desc, cats]))
            source_text = norm(" ".join([credit, raw_credit, artist, ii.get("user", ""), cats]))
            lic, lic_why = normalize_license(meta)
            dto = strip_html(meta.get("DateTimeOriginal", ""))
            ym = re.search(r"\b(18[5-9]\d|19\d\d|20[0-2]\d)\b", dto)
            year = ym.group(1) if ym else ""
            dm = re.search(r"(\d{4})[-:](\d{2})[-:](\d{2})", dto)
            day = "-".join(dm.groups()) if dm else (year or "nodate")
            group = f"commons_{slug(artist, 30)}_{day}"
            flags = []
            if "flickr" in source_text:
                flags.append("tu_flickr_kiem_tra_tac_gia")
            if year and int(year) < 1990:
                flags.append("anh_cu_kiem_tra_khong_to_mau")
            note_src = meta.get("ObjectName") or re.sub(r"^File:|\.[A-Za-z]+$", "", title)
            note = (note_src + (" - " + desc if desc else ""))[:140]
            yield {
                "key": "commons:" + title,
                "title": title,
                "text": text,
                "source_text": source_text,
                "mime": ii.get("mime", ""),
                "width": ii.get("width"), "height": ii.get("height"),
                "sha1": ii.get("sha1"),
                "license": lic, "license_reason": lic_why,
                "license_original": meta.get("LicenseShortName", ""),
                "author": artist[:120],
                "group": group,
                "year": year,
                "note": note.replace("\n", " "),
                "source": "commons",
                "source_url": ii.get("descriptionurl") or
                              "https://commons.wikimedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
                "download_url": ii.get("url"),
                "need_vn_check": need_vn_check,
                "flags": flags,
                "query": query,
            }

    def commons_query(self, params, query_code, query, need_vn_check, max_pages):
        base = {"action": "query", "format": "json", "formatversion": "2", "prop": "imageinfo",
                "iiprop": self.IIPROPS, "iiextmetadatafilter": self.META, "iiextmetadatalanguage": "en",
                "maxlag": "5"}
        base.update(params)
        cont = {}
        for _ in range(max_pages):
            if self.all_full():
                return
            try:
                data = self.net.get_json(COMMONS_API, {**base, **cont})
            except Exception as e:
                print(f"   ! lỗi API: {e}")
                return
            if "error" in data:
                if data["error"].get("code") == "maxlag":
                    print("   ! Wikimedia đang quá tải, chờ 15s")
                    time.sleep(15)
                    continue
                print(f"   ! API báo lỗi: {data['error'].get('info')}")
                return
            pages = (data.get("query") or {}).get("pages") or []
            for cand in self.commons_candidates(pages, query_code, query, need_vn_check):
                self.consider(cand, query_code)
                if self.full(query_code):
                    return
            if "continue" not in data:
                return
            cont = data["continue"]

    def commons_find_categories(self, term):
        try:
            data = self.net.get_json(COMMONS_API, {"action": "query", "format": "json", "formatversion": "2",
                                                   "list": "search", "srsearch": term, "srnamespace": "14",
                                                   "srlimit": "10"})
        except Exception as e:
            print(f"   ! lỗi tìm category: {e}")
            return []
        out = []
        for r in (data.get("query") or {}).get("search") or []:
            t = r["title"]
            tl = norm(t)
            if is_vn(tl) or norm(term) in tl:
                if not contains_any(tl, TOPIC_SKIP_CATS) and not contains_any(tl, SENSITIVE_TEXT):
                    out.append(t)
        return out[:4]

    def commons_subcats(self, cat):
        try:
            data = self.net.get_json(COMMONS_API, {"action": "query", "format": "json", "formatversion": "2",
                                                   "list": "categorymembers", "cmtitle": cat,
                                                   "cmtype": "subcat", "cmlimit": "200"})
        except Exception:
            return []
        return [m["title"] for m in (data.get("query") or {}).get("categorymembers") or []]

    def run_commons(self):
        for t in TOPICS:
            code = t["code"]
            if code not in self.quota or self.full(code):
                continue
            print(f"\n=== [{code}] Commons: duyệt category ===")
            done_cats = set(self.state.setdefault("done_cats", []))
            for term in t["cat_search"]:
                if self.full(code):
                    break
                cats = ["Category:" + term] + self.commons_find_categories(term)
                queue = list(dict.fromkeys(cats))
                depth = {c: 0 for c in queue}
                while queue and not self.full(code):
                    c = queue.pop(0)
                    if c in done_cats:
                        continue
                    print(f" > {c}")
                    self.commons_query({"generator": "categorymembers", "gcmtitle": c, "gcmtype": "file",
                                        "gcmlimit": "50"}, code, c, need_vn_check=False,
                                       max_pages=self.args.max_pages)
                    if self.full(code):
                        break  # chưa duyệt hết: để lần sau làm tiếp
                    done_cats.add(c)
                    self.state["done_cats"] = sorted(done_cats)
                    if depth[c] < self.args.cat_depth:
                        for sc in self.commons_subcats(c):
                            scl = norm(sc)
                            if sc in depth or contains_any(scl, TOPIC_SKIP_CATS) \
                                    or contains_any(scl, SENSITIVE_TEXT) or contains_any(scl, t["exclude"]):
                                continue
                            depth[sc] = depth[c] + 1
                            queue.append(sc)
                    self.save_state()
            print(f"=== [{code}] Commons: tìm theo từ khoá ===")
            done_q = set(self.state.setdefault("done_queries", []))
            for q in t["file_search"]:
                if self.full(code):
                    break
                if q in done_q:
                    continue
                print(f" > tìm: {q}")
                self.commons_query({"generator": "search", "gsrsearch": q, "gsrnamespace": "6",
                                    "gsrlimit": "50"}, code, "search:" + q, need_vn_check=True,
                                   max_pages=self.args.max_pages)
                if not self.full(code):
                    done_q.add(q)
                    self.state["done_queries"] = sorted(done_q)
                self.save_state()

    # ---------- Pexels ----------
    def run_pexels(self):
        key = self.args.pexels_key or os.environ.get("PEXELS_API_KEY")
        if not key:
            return
        hdr = {"Authorization": key}
        for code, queries in PEXELS_QUERIES.items():
            if code not in self.quota:
                continue
            # Pexels chỉ được lấp tối đa --pexels-share chỉ tiêu, phần còn lại ưu tiên ảnh Commons
            cap = round(self.quota[code] * self.args.pexels_share)
            print(f"\n=== [{code}] Pexels (tối đa {cap} ảnh) ===")
            for q in queries:
                for page in range(1, self.args.max_pages + 1):
                    used = self.state.setdefault("pexels_counts", {}).get(code, 0)
                    if used >= cap or self.full(code):
                        break
                    try:
                        data = self.net.get_json(PEXELS_API, {"query": q, "per_page": 80, "page": page},
                                                 headers=hdr)
                    except Exception as e:
                        print(f"   ! lỗi Pexels: {e}")
                        break
                    photos = data.get("photos") or []
                    for ph in photos:
                        before = self.count(code)
                        alt = ph.get("alt") or ""
                        cand = {
                            "key": f"pexels:{ph['id']}",
                            "title": alt or f"pexels {ph['id']}",
                            "text": norm(alt + " " + ph.get("url", "")),
                            "source_text": "",
                            "mime": "image/png" if ph["src"]["original"].lower().endswith(".png") else "image/jpeg",
                            "width": ph.get("width"), "height": ph.get("height"),
                            "license": "pexels", "license_original": "Pexels License",
                            "author": ph.get("photographer", ""),
                            "group": f"pexels_{ph.get('photographer_id', slug(ph.get('photographer', '')))}",
                            "year": "",
                            "note": alt[:140],
                            "source": "pexels",
                            "source_url": ph.get("url"),
                            "download_url": ph["src"]["original"],
                            "need_vn_check": False,   # truy vấn đã có chữ Việt Nam/địa danh
                            "flags": ["pexels_kiem_tra_filter_mau"],
                            "query": "pexels:" + q,
                        }
                        self.consider(cand, code)
                        if self.count(code) > before:
                            pc = self.state["pexels_counts"]
                            pc[code] = pc.get(code, 0) + 1
                        if self.state["pexels_counts"].get(code, 0) >= cap:
                            break
                    self.save_state()
                    if not data.get("next_page"):
                        break

    # ---------- chạy ----------
    def run(self):
        print(f"Thư mục: {self.root}")
        print("Chỉ tiêu:", ", ".join(f"{k}={v}" for k, v in self.quota.items()))
        if self.args.parts > 1:
            print(f"Phần {self.args.part}/{self.args.parts} (mỗi thành viên một phần, không trùng nhau)")
        try:
            if not self.args.no_pexels:
                self.run_pexels()
            self.run_commons()
        except KeyboardInterrupt:
            print("\nDừng. Chạy lại cùng lệnh để làm tiếp.")
        finally:
            self.save_state()
            write_review(self.root)
        print("\nKết quả:")
        for k, v in self.quota.items():
            print(f"  {k:15s} {self.count(k):4d} / {v}")
        print(f"Manifest: {self.manifest_path}")
        print(f"Duyệt bằng mắt: {os.path.join(self.root, 'review.html')}")


# --------------------------------------------------------------------------------------
# Trang duyệt ảnh + áp dụng danh sách loại
# --------------------------------------------------------------------------------------
FLAG_TEXT = {
    "khong_exif_may_anh": "không có EXIF máy ảnh",
    "co_the_mo": "có thể mờ",
    "mau_don_dieu": "màu đơn điệu",
    "qua_toi_hoac_chay_sang": "quá tối/cháy sáng",
    "tu_flickr_kiem_tra_tac_gia": "từ Flickr: xem người đăng có phải tác giả",
    "anh_cu_kiem_tra_khong_to_mau": "ảnh cũ: xem kỹ có bị tô màu",
    "pexels_kiem_tra_filter_mau": "Pexels: xem có filter màu mạnh",
}


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_review(root):
    rows = read_csv(os.path.join(root, "manifest.csv"))
    detail = {r["file"]: r for r in read_csv(os.path.join(root, "_chi_tiet_nguon.csv"))}
    cards = []
    for r in rows:
        d = detail.get(r["file"], {})
        flags = [f for f in (d.get("flags") or "").split(";") if f]
        badges = "".join(f'<span class="b">{html.escape(FLAG_TEXT.get(f, f))}</span>' for f in flags)
        cards.append(
            f'<div class="c" data-f="{html.escape(r["file"])}" data-cat="{r["category"]}">'
            f'<img loading="lazy" src="{html.escape(r["category"])}/{html.escape(r["file"])}">'
            f'<div class="m"><b>{html.escape(r["file"])}</b> · {r["category"]} · {d.get("width","")}×{d.get("height","")}'
            f'<br>{html.escape(r["license"])} · <a href="{html.escape(r["source_url"])}" target="_blank">nguồn</a>'
            f'<br><small>{html.escape(r["note"][:110])}</small><br>{badges}</div></div>')
    cats = sorted({r["category"] for r in rows})
    opts = "".join(f'<option value="{c}">{c}</option>' for c in cats)
    page = f"""<!doctype html><html lang="vi"><meta charset="utf-8"><title>Duyệt ảnh {html.escape(os.path.basename(root))}</title>
<style>
body{{font:14px system-ui,sans-serif;margin:0;background:#f4f4f2;color:#222}}
header{{position:sticky;top:0;background:#fff;padding:10px 16px;border-bottom:1px solid #ddd;display:flex;gap:12px;align-items:center;z-index:2;flex-wrap:wrap}}
.g{{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px;padding:16px}}
.c{{background:#fff;border:3px solid transparent;border-radius:8px;overflow:hidden;cursor:pointer}}
.c img{{width:100%;height:220px;object-fit:contain;background:#ddd;display:block}}
.c.x{{border-color:#c62828;opacity:.45}} .m{{padding:6px 8px;line-height:1.45}}
.b{{display:inline-block;background:#fff3cd;border-radius:4px;padding:0 5px;margin:2px 3px 0 0;font-size:12px}}
button{{padding:6px 12px}}
</style>
<header><b>{len(rows)} ảnh</b><span>Bấm vào ảnh để đánh dấu LOẠI (viền đỏ). Mở ảnh gốc: nháy đúp.</span>
<select id="cat"><option value="">Tất cả nhóm</option>{opts}</select>
<label><input type="checkbox" id="fl"> chỉ ảnh có cảnh báo</label>
<span id="n">0 ảnh bị loại</span><button id="dl">Tải rejects.txt</button></header>
<div class="g">{''.join(cards)}</div>
<script>
const K='rej_'+location.pathname; let rej=new Set();
try{{rej=new Set(JSON.parse(localStorage.getItem(K)||'[]'))}}catch(e){{}}
const cs=[...document.querySelectorAll('.c')];
function upd(){{cs.forEach(c=>c.classList.toggle('x',rej.has(c.dataset.f)));document.getElementById('n').textContent=rej.size+' ảnh bị loại';try{{localStorage.setItem(K,JSON.stringify([...rej]))}}catch(e){{}}}}
cs.forEach(c=>{{c.onclick=()=>{{const f=c.dataset.f;rej.has(f)?rej.delete(f):rej.add(f);upd()}};c.ondblclick=e=>{{e.stopPropagation();window.open(c.querySelector('img').src)}}}});
function filt(){{const v=document.getElementById('cat').value,o=document.getElementById('fl').checked;cs.forEach(c=>{{c.style.display=((!v||c.dataset.cat==v)&&(!o||c.querySelector('.b')))?'':'none'}})}}
document.getElementById('cat').onchange=filt;document.getElementById('fl').onchange=filt;
document.getElementById('dl').onclick=()=>{{const b=new Blob([[...rej].join('\\n')+'\\n'],{{type:'text/plain'}});const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='rejects.txt';a.click()}};
upd();
</script></html>"""
    with open(os.path.join(root, "review.html"), "w", encoding="utf-8") as f:
        f.write(page)


def apply_rejects(root, rej_path):
    with open(rej_path, encoding="utf-8") as f:
        rej = {ln.strip() for ln in f if ln.strip()}
    rows = read_csv(os.path.join(root, "manifest.csv"))
    drows = read_csv(os.path.join(root, "_chi_tiet_nguon.csv"))
    state_path = os.path.join(root, "_state.json")
    state = json.load(open(state_path, encoding="utf-8")) if os.path.exists(state_path) else {}
    trash = os.path.join(root, "_bi_loai")
    os.makedirs(trash, exist_ok=True)
    keep, moved = [], 0
    for r in rows:
        if r["file"] in rej:
            src = os.path.join(root, r["category"], r["file"])
            if os.path.exists(src):
                os.replace(src, os.path.join(trash, r["file"]))
                moved += 1
            if state:
                state["counts"][r["category"]] = max(0, state["counts"].get(r["category"], 0) - 1)
                state["groups"][r["group"]] = max(0, state["groups"].get(r["group"], 0) - 1)
                state.setdefault("rejected_files", []).append(r["file"])
        else:
            keep.append(r)
    with open(os.path.join(root, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
        w.writeheader()
        w.writerows(keep)
    with open(os.path.join(root, "_chi_tiet_nguon.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=DETAIL_COLS)
        w.writeheader()
        w.writerows([d for d in drows if d["file"] not in rej])
    if state:
        # ảnh bị loại vẫn nằm trong "seen" nên lần chạy sau không tải lại
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False)
    write_review(root)
    print(f"Đã chuyển {moved} ảnh vào {trash}. Còn {len(keep)} ảnh trong manifest.")
    print("Chạy lại lệnh thu thập để bù số ảnh bị loại.")


def main():
    ap = argparse.ArgumentParser(description="Thu thập ảnh màu thật về Việt Nam (Commons + Pexels)")
    ap.add_argument("--member", required=True, help="mã thành viên, ví dụ tv3")
    ap.add_argument("--contact", default="", help="email liên hệ (Wikimedia yêu cầu User-Agent có liên hệ)")
    ap.add_argument("--out", default="vn-color", help="thư mục gốc (mặc định vn-color)")
    ap.add_argument("--scale", type=float, default=1.0, help="nhân chỉ tiêu, ví dụ 0.17 nếu 6 người chia nhau")
    ap.add_argument("--only", default="", help="chỉ làm các nhóm này, ví dụ quan_phuc,do_vat_xua")
    ap.add_argument("--part", type=int, default=1, help="phần của bạn (1..parts)")
    ap.add_argument("--parts", type=int, default=1, help="tổng số người chạy song song để không trùng ảnh")
    ap.add_argument("--min-side", type=int, default=512)
    ap.add_argument("--max-per-group", type=int, default=25, help="tối đa ảnh cùng tác giả + cùng ngày")
    ap.add_argument("--max-pages", type=int, default=20, help="số trang kết quả tối đa mỗi truy vấn")
    ap.add_argument("--cat-depth", type=int, default=2, help="độ sâu duyệt category con")
    ap.add_argument("--delay", type=float, default=1.0, help="giây chờ giữa hai request")
    ap.add_argument("--pexels-key", default="", help="API key Pexels (hoặc biến môi trường PEXELS_API_KEY)")
    ap.add_argument("--pexels-share", type=float, default=0.3, help="tỉ lệ tối đa mỗi nhóm lấy từ Pexels")
    ap.add_argument("--no-pexels", action="store_true")
    ap.add_argument("--review", action="store_true", help="chỉ tạo lại review.html")
    ap.add_argument("--apply-rejects", default="", help="file rejects.txt tải từ review.html")
    args = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9]+", args.member):
        sys.exit("--member chỉ gồm chữ và số, ví dụ tv3")
    if not 1 <= args.part <= args.parts:
        sys.exit("--part phải nằm trong 1..--parts")
    root = os.path.join(args.out, args.member)
    if args.review:
        write_review(root)
        return print(f"Đã tạo {os.path.join(root, 'review.html')}")
    if args.apply_rejects:
        return apply_rejects(root, args.apply_rejects)
    if not args.contact:
        print("Gợi ý: thêm --contact email@cua.ban để Wikimedia không chặn request.")
        args.contact = "no-contact-given"
    Collector(args).run()


if __name__ == "__main__":
    main()
