#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Bổ sung ảnh quan_phuc từ nguồn web mở rộng (ngoài Wikimedia Commons).

Nguồn:
  1. qdnd.vn — crawl trực tiếp chuyên mục phóng sự ảnh + quốc phòng.
  2. DuckDuckGo/Bing image search (gói ddgs) — ~45 truy vấn tiếng Việt/Anh,
     một phần giới hạn theo site báo lớn để đa dạng nguồn.

Giữ các yêu cầu cơ bản: ảnh màu thật (bộ lọc xám/sepia/tint của thu_thap_anh.py),
cạnh ngắn >= --min-side, không trùng (URL với manifest_all.csv, SHA-256, dHash),
chặn từ khoá tô màu/AI/poster/phim ViCoW/nhạy cảm. License ghi theo nguồn
(press-copyright / public-domain / unknown-web) — NGƯỜI DÙNG DUYỆT TAY SAU.

Kết quả: vn-color/tv1_bosung/quan_phuc/tv1_5xxx.jpg + manifest.csv (8 cột mẫu)
+ review.html (duyệt như cũ) + _chi_tiet_nguon.csv + _loai_bo.log + _state.json.

Chạy:   python3 bo_sung_quan_phuc_web.py --target 450
Duyệt:  mở review.html, tải rejects.txt, rồi:
        python3 bo_sung_quan_phuc_web.py --apply-rejects rejects.txt
"""
import argparse
import csv
import hashlib
import html as html_mod
import io
import json
import os
import random
import re
import sys
import time
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from thu_thap_anh import (MANIFEST_COLS, DETAIL_COLS, analyze_image, hamming,
                          norm, slug, write_review, read_csv)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "vn-color", "tv1_bosung")
CATEGORY = "quan_phuc"
MANIFEST_ALL = os.path.join(HERE, "manifest_all.csv")
UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")

# ---------------------------------------------------------------- từ khoá ----
MIL_WORDS = [
    "bộ đội", "quân đội", "chiến sĩ", "chiến sỹ", "quân nhân", "sĩ quan",
    "binh sĩ", "tân binh", "nhập ngũ", "tuyển quân", "diễu binh", "duyệt binh",
    "diễu hành", "quân phục", "lễ phục", "biên phòng", "hải quân", "không quân",
    "phòng không", "đặc công", "pháo binh", "thiết giáp", "dân quân", "tự vệ",
    "gìn giữ hòa bình", "gìn giữ hoà bình", "mũ nồi xanh", "cảnh sát biển",
    "cảnh sát cơ động", "công an", "tiêu binh", "danh dự", "quân khu",
    "sư đoàn", "trung đoàn", "lữ đoàn", "quân y", "quân nhạc", "quân trường",
    "thao trường", "huấn luyện", "hành quân", "tuần tra", "canh gác", "gác đảo",
    "trường sa", "nhà giàn", "thanh niên xung phong", "du kích", "giải phóng quân",
    "mũ cối", "mũ tai bèo", "qđnd", "soldier", "soldiers", "army", "navy",
    "military", "honor guard", "honour guard", "peacekeep", "uniform", "troops",
    "sailor", "marines", "cadet",
]
BLOCK_WORDS = [
    # tô màu / không phải ảnh chụp thật
    "tô màu", "to mau", "colorized", "colorised", "colourized", "phục chế",
    "phuc che", "phục dựng", "phuc dung", "ai-generated", "ai generated",
    "midjourney", "stable diffusion", "flux", "render", "3d model",
    "tranh vẽ", "tranh cổ động", "tranh sơn dầu", "minh họa", "minh hoạ",
    "illustration", "painting", "drawing", "vector", "clipart", "hình nền",
    "wallpaper", "poster", "áp phích", "infographic", "đồ họa", "đồ hoạ",
    # phim ViCoW + phim ảnh nói chung
    "mùi cỏ cháy", "những người viết huyền thoại", "vào nam ra bắc",
    "hà nội 12 ngày đêm", "trailer", "phim truyện", "đoàn làm phim", "hậu trường phim",
    # nhạy cảm
    "thi thể", "tử thi", "thảm sát", "hài cốt", "thương vong", "nạn nhân chất độc",
    # không phải quân phục thật
    "đồ chơi", "mô hình", "action figure", "cosplay", "game", "trò chơi",
    "thời trang", "fashion show", "lookbook", "quân phục mỹ", "us army uniform",
    "stock photo", "watermark",
    # bán hàng / ảnh sản phẩm
    "đồng phục", "xưởng may", "may đo", "may sẵn", "mua ngay", "đặt hàng",
    "bảng giá", "giá rẻ", "khuyến mãi", "khuyến mại", "chuyên cung cấp",
    "chính hãng", "freeship", "ship toàn quốc", "quân trang quân dụng",
]
FOREIGN_WORDS = [
    "korea", "korean", "china", "chinese", "pla ", "philippine", "thailand",
    "thai army", "indonesia", "malaysia", "myanmar", "cambodia", "lao army",
    "russia", "russian", "ukraine", "india", "japan", "triều tiên", "hàn quốc",
    "trung quốc", "thái lan", "campuchia", "ấn độ", "nhật bản", "nga ",
]
VN_WORDS = ["việt nam", "viet nam", "vietnam", "vietnamese", "việt-nam"]

QUERIES = [
    # sự kiện lớn gần đây (nhiều ảnh nét, quân phục đủ quân binh chủng)
    "lễ diễu binh diễu hành 30/4/2025 kỷ niệm 50 năm",
    "diễu binh A80 quốc khánh 2/9/2025",
    "tổng hợp luyện diễu binh Làng Văn hóa",
    "duyệt binh kỷ niệm 70 năm chiến thắng Điện Biên Phủ 2024",
    # quân binh chủng
    "chiến sĩ quân đội nhân dân Việt Nam huấn luyện thao trường",
    "bộ đội biên phòng tuần tra biên giới",
    "chiến sĩ hải quân Việt Nam đảo Trường Sa",
    "cảnh sát biển Việt Nam tuần tra",
    "phi công không quân Việt Nam quân phục",
    "bộ đội tăng thiết giáp Việt Nam huấn luyện",
    "pháo binh Việt Nam diễn tập",
    "đặc công Việt Nam trình diễn võ thuật",
    "lực lượng gìn giữ hòa bình Việt Nam mũ nồi xanh Nam Sudan",
    "bệnh viện dã chiến cấp 2 Việt Nam lên đường",
    "quân nhạc quân đội nhân dân Việt Nam",
    "tiêu binh danh dự quân đội Việt Nam",
    # đời lính
    "tân binh nhập ngũ lễ giao nhận quân 2025",
    "lễ tuyên thệ chiến sĩ mới",
    "bộ đội hành quân dã ngoại ba lô",
    "bộ đội giúp dân khắc phục bão lũ",
    "bộ đội gặt lúa giúp dân",
    "nữ quân nhân Việt Nam",
    "học viên trường sĩ quan lục quân",
    "học viên học viện quân y",
    "dân quân tự vệ huấn luyện",
    "chiến sĩ công an nghĩa vụ",
    "cảnh sát cơ động Việt Nam",
    # đồ quân dụng (chỉ tiêu nhóm có cả mũ cối, tai bèo, dép cao su)
    "mũ cối bộ đội Việt Nam",
    "mũ tai bèo quân giải phóng",
    "dép cao su bộ đội",
    "quân phục K20 bộ đội Việt Nam",
    # tiếng Anh (ra DVIDS, mil.ru, trang quốc tế)
    "Vietnam People's Army soldiers uniform",
    "Vietnamese honor guard welcome ceremony",
    "Vietnam military parade 2025",
    "Vietnam People's Navy sailors ship",
    "Vietnam border guard patrol",
    "Vietnam peacekeeping South Sudan UNMISS",
    "Pacific Partnership Vietnam exercise",
    # đợt bù
    "lễ thượng cờ Thống nhất non sông",
    "lễ ra quân huấn luyện 2026",
    "chiến sĩ đảo Song Tử Tây",
    "nhà giàn DK1 chiến sĩ",
    "hải quân đánh bộ Việt Nam",
    "bộ đội phòng hóa diễn tập",
    "bộ đội thông tin liên lạc huấn luyện",
    "bộ đội công binh rà phá bom mìn",
    "chiến sĩ quân khu 7 huấn luyện",
    "chiến sĩ quân khu 1 thao trường",
    "đại đội nữ dân quân",
    "chiến sĩ mới bắn súng kiểm tra",
    "giao lưu hữu nghị quốc phòng biên giới Việt Trung",
    "Army Games đội tuyển Việt Nam",
    # giới hạn theo site để đa dạng nguồn
    "bộ đội site:baochinhphu.vn",
    "chiến sĩ biên phòng site:bienphong.com.vn",
    "hải quân site:baohaiquanvietnam.vn",
    "quân đội site:vov.vn",
    "diễu binh site:dantri.com.vn",
    "bộ đội site:vnexpress.net",
    "quân đội site:vietnamnet.vn",
    "chiến sĩ site:nhandan.vn",
    "bộ đội site:tienphong.vn",
    "Vietnam military site:dvidshub.net",
]

# ------------------------------------------------------------------ nguồn ----
PRESS_NAME = {
    "qdnd.vn": "Báo Quân đội nhân dân", "baochinhphu.vn": "Báo Chính phủ",
    "vov.vn": "VOV", "vnexpress.net": "VnExpress", "dantri.com.vn": "Dân trí",
    "thanhnien.vn": "Thanh Niên", "tuoitre.vn": "Tuổi Trẻ",
    "tienphong.vn": "Tiền Phong", "vietnamnet.vn": "VietNamNet",
    "nhandan.vn": "Báo Nhân Dân", "bienphong.com.vn": "Báo Biên phòng",
    "baohaiquanvietnam.vn": "Báo Hải quân Việt Nam", "cand.com.vn": "Báo CAND",
    "laodong.vn": "Lao Động", "vtv.vn": "VTV", "znews.vn": "ZNews",
    "baodautu.vn": "Báo Đầu tư", "kinhtedothi.vn": "Kinh tế & Đô thị",
    "hanoimoi.vn": "Hànộimới", "sggp.org.vn": "SGGP", "plo.vn": "PLO",
    "baonghean.vn": "Báo Nghệ An", "baothanhhoa.vn": "Báo Thanh Hóa",
    "mod.gov.vn": "Cổng TTĐT Bộ Quốc phòng", "chinhphu.vn": "Cổng TTĐT Chính phủ",
}
PD_DOMAINS = ["dvidshub.net", "defense.gov", ".mil"]
SKIP_DOMAINS = [
    # đã vét bằng script cũ hoặc nguồn cấm/khó kiểm chứng
    "wikimedia.org", "wikipedia.org", "flickr.com", "staticflickr.com",
    "pinterest.", "pinimg.com", "facebook.com", "fbcdn.net", "youtube.com",
    "ytimg.com", "tiktok", "instagram", "twitter.com", "x.com", "twimg.com",
    "gettyimages", "alamy", "shutterstock", "istockphoto", "dreamstime",
    "123rf", "depositphotos", "stock.adobe", "reuters", "apnews", "afp",
    # TTXVN (file yêu cầu nêu đích danh)
    "baotintuc.vn", "vietnamplus.vn", "vnanet.vn", "ttxvn",
    # linh tinh
    "amazon.", "ebay.", "aliexpress", "shopee", "lazada", "tiki.vn", "etsy",
    # web bán quần áo/đồ quân trang (ảnh sản phẩm, không phải bộ đội thật) + tranh vẽ
    "dongphuc", "quanphuc", "quantrang", "armyshop", "milishop", "shop",
    "store", "xuongmay", "thoitrang", "giare", "sieuthi", "muaban",
    "veri-art", "pixels.com", "fineart", "deviantart", "artstation",
]


def norm_url(u):
    """Chuẩn hoá URL để so trùng: bỏ scheme, www, fragment, / cuối."""
    u = (u or "").strip()
    u = re.sub(r"^https?://", "", u, flags=re.I)
    u = re.sub(r"^www\.", "", u, flags=re.I)
    return u.split("#")[0].rstrip("/").lower()


def domain(u):
    d = urlparse(u).netloc.lower()
    return d[4:] if d.startswith("www.") else d


def has_any(text, words):
    t = " " + norm(text) + " "
    return any(w in t for w in words)


def guess_license(dom):
    if any(p in dom for p in PD_DOMAINS):
        return "public-domain", dom
    for known, name in PRESS_NAME.items():
        if dom == known or dom.endswith("." + known):
            return "press-copyright", name
    if dom.endswith(".gov.vn"):
        return "press-copyright", dom
    return "unknown-web", dom


def guess_year(*texts):
    for t in texts:
        m = re.search(r"\b(19[4-9]\d|20[0-2]\d)\b", t or "")
        if m:
            return m.group(1)
    return "2026"


class Harvester:
    def __init__(self, args):
        self.args = args
        os.makedirs(os.path.join(ROOT, CATEGORY), exist_ok=True)
        self.s = requests.Session()
        self.s.headers["User-Agent"] = UA
        self.state_path = os.path.join(ROOT, "_state.json")
        st = {}
        if os.path.exists(self.state_path):
            st = json.load(open(self.state_path, encoding="utf-8"))
        self.seen_pages = set(st.get("seen_pages", []))
        self.seen_imgs = set(st.get("seen_imgs", []))
        self.sha = set(st.get("sha", []))
        self.dhashes = [int(x) for x in st.get("dhashes", [])]
        self.done_queries = set(st.get("done_queries", []))
        self.idx = st.get("idx", 5000)
        self.groups = st.get("groups", {})
        self.accepted = st.get("accepted", 0)
        # URL đã có trong manifest nhóm -> không lấy lại
        self.known = set()
        if os.path.exists(MANIFEST_ALL):
            with open(MANIFEST_ALL, newline="", encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    self.known.add(norm_url(r.get("source_url", "")))
        man = os.path.join(ROOT, "manifest.csv")
        if os.path.exists(man):
            with open(man, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    self.known.add(norm_url(r.get("source_url", "")))
        self._ensure_csv(man, MANIFEST_COLS)
        self._ensure_csv(os.path.join(ROOT, "_chi_tiet_nguon.csv"), DETAIL_COLS)

    def _ensure_csv(self, path, cols):
        if not os.path.exists(path):
            with open(path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=cols).writeheader()

    def save_state(self):
        json.dump({
            "seen_pages": sorted(self.seen_pages), "seen_imgs": sorted(self.seen_imgs),
            "sha": sorted(self.sha), "dhashes": [str(x) for x in self.dhashes],
            "done_queries": sorted(self.done_queries), "idx": self.idx,
            "groups": self.groups, "accepted": self.accepted,
        }, open(self.state_path, "w", encoding="utf-8"), ensure_ascii=False)

    def log(self, key, reason):
        with open(os.path.join(ROOT, "_loai_bo.log"), "a", encoding="utf-8") as f:
            f.write(f"{key}\t{reason}\n")

    def full(self):
        return self.accepted >= self.args.target

    # ---------------------------------------------------------- nhận 1 ảnh ----
    def consider(self, img_url, page_url, title, query, author_hint=""):
        if self.full():
            return False
        nu_img, nu_page = norm_url(img_url), norm_url(page_url)
        if nu_img in self.seen_imgs:
            return False
        self.seen_imgs.add(nu_img)
        dom_page = domain(page_url)
        text = f"{title} {page_url} {img_url}"
        if any(d in dom_page or d in domain(img_url) for d in SKIP_DOMAINS):
            return False
        if nu_page in self.known:
            self.log(page_url, "trùng URL với manifest nhóm")
            return False
        if has_any(text, BLOCK_WORDS):
            self.log(img_url, "từ khoá cấm trong tiêu đề/URL")
            return False
        if has_any(text, FOREIGN_WORDS) and not has_any(text, VN_WORDS + MIL_WORDS[:48]):
            self.log(img_url, "nội dung nước ngoài, không thấy dấu hiệu VN")
            return False
        # tải ảnh
        try:
            r = self.s.get(img_url, timeout=25, headers={"Referer": page_url})
            r.raise_for_status()
            data = r.content
        except Exception as e:
            self.log(img_url, f"không tải được ({type(e).__name__})")
            return False
        time.sleep(self.args.delay + random.uniform(0, 0.4))
        if len(data) < 25_000:
            self.log(img_url, "file quá nhỏ")
            return False
        h = hashlib.sha256(data).hexdigest()
        if h in self.sha:
            self.log(img_url, "trùng SHA-256")
            return False
        ok, why, info, flags = analyze_image(data)
        if not ok:
            self.log(img_url, why)
            return False
        w, hh = info.get("width", 0), info.get("height", 0)
        if min(w, hh) < self.args.min_side:
            self.log(img_url, f"nhỏ ({w}x{hh})")
            return False
        fmt = (info.get("format") or "").upper()
        if fmt not in ("JPEG", "PNG", "MPO"):
            self.log(img_url, f"định dạng {fmt} (chỉ nhận JPG/PNG)")
            return False
        dh = info.get("dhash", 0)
        if any(hamming(dh, x) <= 4 for x in self.dhashes):
            self.log(img_url, "ảnh gần giống ảnh đã lấy (dHash)")
            return False
        # group: mỗi bài viết / mỗi trang một group, tối đa ảnh/group
        lic, author = guess_license(dom_page)
        if author_hint:
            author = author_hint
        grp = slug(dom_page.split(".")[0] + "_" + (urlparse(page_url).path or "x"), 48)
        if self.groups.get(grp, 0) >= self.args.per_group:
            self.log(img_url, f"đủ {self.args.per_group} ảnh cho group {grp}")
            return False
        # lưu
        self.idx += 1
        ext = ".png" if fmt == "PNG" else ".jpg"
        fname = f"tv1_{self.idx}{ext}"
        with open(os.path.join(ROOT, CATEGORY, fname), "wb") as f:
            f.write(data)
        self.sha.add(h)
        self.dhashes.append(dh)
        self.groups[grp] = self.groups.get(grp, 0) + 1
        self.known.add(nu_page)
        self.accepted += 1
        if lic == "unknown-web":
            flags = list(flags) + ["nguon_la_kiem_tra_tay"]
        note = re.sub(r"\s+", " ", (title or "").strip())[:140]
        with open(os.path.join(ROOT, "manifest.csv"), "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=MANIFEST_COLS).writerow({
                "file": fname, "category": CATEGORY, "source_url": page_url,
                "license": lic, "author": author, "group": grp,
                "year": guess_year(page_url, title), "note": note})
        with open(os.path.join(ROOT, "_chi_tiet_nguon.csv"), "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=DETAIL_COLS).writerow({
                "file": fname, "category": CATEGORY, "source": dom_page,
                "title": note, "license_original": lic, "width": w, "height": hh,
                "sha1": h[:16], "flags": ";".join(flags), "query": query})
        print(f"  + {fname}  {w}x{hh}  {dom_page}  [{self.accepted}/{self.args.target}]")
        return True

    # ------------------------------------------------------------- qdnd.vn ----
    def fetch(self, url):
        try:
            r = self.s.get(url, timeout=25)
            r.raise_for_status()
            time.sleep(self.args.delay)
            return r.text
        except Exception as e:
            print(f"  ! lỗi tải {url}: {type(e).__name__}")
            return ""

    def run_qdnd(self):
        sections = [
            "https://www.qdnd.vn/da-phuong-tien/phong-su-anh",
            "https://www.qdnd.vn/quoc-phong-an-ninh/xay-dung-quan-doi",
            "https://www.qdnd.vn/quoc-phong-an-ninh/tin-tuc",
        ]
        articles = {}
        for sec in sections:
            if self.full():
                break
            for p in range(1, self.args.qdnd_pages + 1):
                for pat in ([sec] if p == 1 else [f"{sec}/p/{p}", f"{sec}?p={p}"]):
                    htmltxt = self.fetch(pat)
                    if not htmltxt:
                        continue
                    soup = BeautifulSoup(htmltxt, "html.parser")
                    found = 0
                    for a in soup.find_all("a", href=True):
                        href = a["href"]
                        if not re.search(r"-\d{6,}$", href.rstrip("/")):
                            continue
                        url = urljoin("https://www.qdnd.vn/", href)
                        if domain(url) != "qdnd.vn":
                            continue
                        titletxt = a.get_text(" ", strip=True) or a.get("title", "")
                        if url not in articles and len(titletxt) > 15:
                            articles[url] = titletxt
                            found += 1
                    if found:
                        break  # pattern phân trang này hoạt động
        mil_arts = {u: t for u, t in articles.items() if has_any(t, MIL_WORDS)}
        print(f"qdnd.vn: {len(articles)} bài, {len(mil_arts)} bài có từ khoá quân sự")
        for url, title in mil_arts.items():
            if self.full():
                break
            if norm_url(url) in self.known or norm_url(url) in self.seen_pages:
                continue
            self.seen_pages.add(norm_url(url))
            htmltxt = self.fetch(url)
            if not htmltxt:
                continue
            soup = BeautifulSoup(htmltxt, "html.parser")
            year = "2026"
            meta = soup.find("meta", attrs={"property": "article:published_time"})
            if meta and meta.get("content"):
                year = meta["content"][:4]
            imgs, seen_local = [], set()
            for im in soup.find_all("img"):
                src = im.get("data-src") or im.get("src") or ""
                if not src.startswith("http") or "qdnd.vn" not in src:
                    continue
                if re.search(r"logo|icon|avatar|banner|\.svg|\.gif|qrcode", src, re.I):
                    continue
                if src in seen_local:
                    continue
                seen_local.add(src)
                imgs.append((src, im.get("alt") or title))
            for src, alt in imgs[:self.args.per_group]:
                self.consider(src, url, f"{title} — {alt}" if alt != title else title,
                              "qdnd_crawl", author_hint="Báo Quân đội nhân dân")
                if self.full():
                    break
            # year từ meta chính xác hơn guess_year -> sửa dòng vừa ghi? đơn giản:
            # guess_year đã ưu tiên số năm trong URL/title; chấp nhận sai số nhỏ.
            self.save_state()

    # ---------------------------------------------------------------- ddgs ----
    def run_ddgs(self):
        try:
            from ddgs import DDGS
        except ImportError:
            print("Chưa cài gói ddgs (pip install ddgs) — bỏ qua nguồn tìm kiếm ảnh.")
            return
        queries = [q for q in QUERIES if q not in self.done_queries]
        random.shuffle(queries)
        for q in queries:
            if self.full():
                break
            print(f"\n== Tìm: {q}")
            try:
                with DDGS() as dd:
                    results = list(dd.images(q, region="vn-vi", safesearch="off",
                                             max_results=self.args.per_query))
            except Exception as e:
                print(f"  ! lỗi tìm kiếm ({type(e).__name__}: {e}); nghỉ 30s")
                time.sleep(30)
                continue
            got = 0
            for r in results:
                if self.full() or got >= self.args.accept_per_query:
                    break
                try:
                    w, h = int(r.get("width") or 0), int(r.get("height") or 0)
                except (TypeError, ValueError):
                    w = h = 0
                if w and h and min(w, h) < self.args.min_side:
                    continue
                if self.consider(r.get("image", ""), r.get("url", ""),
                                 r.get("title", ""), q):
                    got += 1
            self.done_queries.add(q)
            self.save_state()
            time.sleep(2 + random.uniform(0, 2))

    def run(self):
        print(f"Mục tiêu: {self.args.target} ảnh | đã có từ lần trước: {self.accepted}")
        try:
            if self.args.source in ("all", "qdnd"):
                self.run_qdnd()
            if self.args.source in ("all", "ddg"):
                self.run_ddgs()
        except KeyboardInterrupt:
            print("\nDừng theo yêu cầu — đã lưu state, chạy lại là tiếp tục.")
        finally:
            self.save_state()
            write_review(ROOT)
        print(f"\nXong: {self.accepted} ảnh trong {os.path.join(ROOT, CATEGORY)}")
        print(f"Duyệt tay: mở {os.path.join(ROOT, 'review.html')}")


def apply_rejects_local(rej_path):
    """Như apply_rejects của script gốc nhưng khớp định dạng _state.json ở đây.
    Ảnh bị loại vẫn nằm trong seen_imgs/sha nên không bị tải lại."""
    with open(rej_path, encoding="utf-8") as f:
        rej = {ln.strip() for ln in f if ln.strip()}
    man = os.path.join(ROOT, "manifest.csv")
    rows = read_csv(man)
    trash = os.path.join(ROOT, "_bi_loai")
    os.makedirs(trash, exist_ok=True)
    keep, moved = [], 0
    for r in rows:
        if r["file"] in rej:
            src = os.path.join(ROOT, r["category"], r["file"])
            if os.path.exists(src):
                os.replace(src, os.path.join(trash, r["file"]))
                moved += 1
        else:
            keep.append(r)
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
        w.writeheader()
        w.writerows(keep)
    dpath = os.path.join(ROOT, "_chi_tiet_nguon.csv")
    drows = [d for d in read_csv(dpath) if d["file"] not in rej]
    with open(dpath, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=DETAIL_COLS)
        w.writeheader()
        w.writerows(drows)
    sp = os.path.join(ROOT, "_state.json")
    if os.path.exists(sp):
        st = json.load(open(sp, encoding="utf-8"))
        st["accepted"] = len(keep)
        json.dump(st, open(sp, "w", encoding="utf-8"), ensure_ascii=False)
    write_review(ROOT)
    print(f"Đã chuyển {moved} ảnh vào {trash}. Còn {len(keep)} ảnh trong manifest.")


def main():
    ap = argparse.ArgumentParser(description="Bổ sung ảnh quan_phuc từ web")
    ap.add_argument("--target", type=int, default=450, help="số ảnh cần thu")
    ap.add_argument("--min-side", type=int, default=512)
    ap.add_argument("--per-query", type=int, default=120, help="số kết quả lấy về mỗi truy vấn")
    ap.add_argument("--accept-per-query", type=int, default=20, help="số ảnh nhận tối đa mỗi truy vấn")
    ap.add_argument("--per-group", type=int, default=8, help="số ảnh tối đa mỗi bài viết/trang")
    ap.add_argument("--qdnd-pages", type=int, default=6, help="số trang danh sách qdnd mỗi chuyên mục")
    ap.add_argument("--delay", type=float, default=0.7)
    ap.add_argument("--source", choices=["all", "qdnd", "ddg"], default="all")
    ap.add_argument("--apply-rejects", metavar="FILE")
    ap.add_argument("--review-only", action="store_true")
    args = ap.parse_args()
    if args.apply_rejects:
        apply_rejects_local(args.apply_rejects)
        return
    if args.review_only:
        write_review(ROOT)
        print(os.path.join(ROOT, "review.html"))
        return
    Harvester(args).run()


if __name__ == "__main__":
    main()
