"""
╔══════════════════════════════════════════════════════════════╗
║           هيرو زان - وكيل الذكاء الاصطناعي المحلي           ║
║                     النسخة الكاملة v4.0                      ║
║         أوفلاين بالكامل - faster-whisper + Piper TTS         ║
║         🎨 وجه كارتوني احترافي + ريأكشن الكاميرا             ║
╚══════════════════════════════════════════════════════════════╝
"""

import os
import sys
import threading
import time
import subprocess
import re
import json
import base64
import random
import math
import tempfile
import urllib.request
import urllib.parse
from datetime import datetime

import numpy as np
import tkinter as tk
import customtkinter as ctk
import sounddevice as sd
from scipy.io.wavfile import write as wav_write

try:
    from faster_whisper import WhisperModel
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False
    print("[تحذير] faster-whisper غير مثبت: pip install faster-whisper")

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False
    print("[تحذير] Ollama غير مثبت")

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    print("[تحذير] OpenCV غير مثبت: pip install opencv-python")

try:
    from openwakeword.model import Model as WakeWordModel
    WAKEWORD_AVAILABLE = True
except ImportError:
    WAKEWORD_AVAILABLE = False


# ══════════════════════════════════════════════════════════════
#  الإعدادات
# ══════════════════════════════════════════════════════════════
class Config:
    CHAT_MODEL      = "hero-zan"
    VISION_MODEL    = "moondream"
    WHISPER_SIZE    = "Systran/faster-whisper-medium"
    WHISPER_DEVICE  = "cpu"
    WHISPER_COMPUTE = "int8"
    CAMERA_INDEX    = 0
    PIPER_EXE       = "/home/mohamedheroo/hero-zan/venv/bin/piper"
    PIPER_MODEL     = "/home/mohamedheroo/piper-voices/ar_JO-kareem-medium.onnx"
    PIPER_CONFIG    = "/home/mohamedheroo/piper-voices/ar_JO-kareem-medium.onnx.json"
    MIC_INDEX       = None
    SAMPLE_RATE     = 16000
    TMP_WAV         = "/home/mohamedheroo/hero-zan/_tmp_zwan.wav"
    TMP_SPEECH      = "/home/mohamedheroo/hero-zan/_zwan_speech.wav"
    TMP_PHOTO       = "/home/mohamedheroo/hero-zan/_zwan_photo.jpg"
    MEMORY_FILE     = "/home/mohamedheroo/hero-zan/hero_zwan_memory.json"
    MAX_HISTORY     = 20
    CONTEXT_TURNS   = 6
    SEARCH_ENABLED  = True
    SEARCH_TIMEOUT  = 8
    WAKE_WORD_MODEL = None
    WAKE_THRESHOLD  = 0.7
    TTS_CHUNK_MAX   = 300


# ══════════════════════════════════════════════════════════════
#  الكاميرا
# ══════════════════════════════════════════════════════════════
class CameraTool:

    @staticmethod
    def capture():
        if not CV2_AVAILABLE:
            return None
        try:
            cap = cv2.VideoCapture(Config.CAMERA_INDEX)
            if not cap.isOpened():
                return None
            print("[Camera] ⏳ جاري تعديل الإضاءة...")
            for _ in range(30):
                cap.read()
            time.sleep(0.5)
            ret, frame = cap.read()
            cap.release()
            if not ret or frame is None:
                return None
            cv2.imwrite(Config.TMP_PHOTO, frame)
            print(f"[Camera] ✅ صورة محفوظة")
            return Config.TMP_PHOTO
        except Exception as e:
            print(f"[Camera Error] {e}")
            return None

    @staticmethod
    def analyze_and_translate(question="What do you see in this image?"):
        if not OLLAMA_AVAILABLE:
            return "Ollama غير متاح."
        photo_path = CameraTool.capture()
        if not photo_path:
            return "عذراً، فشل فتح الكاميرا."
        try:
            with open(photo_path, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode()
            moon_resp = ollama.chat(
                model=Config.VISION_MODEL,
                messages=[{"role": "user", "content": question, "images": [img_b64]}]
            )
            english_desc = moon_resp["message"]["content"].strip()
            print(f"[Moondream] {english_desc}")
            translate_resp = ollama.chat(
                model=Config.CHAT_MODEL,
                messages=[{
                    "role": "system",
                    "content": (
                        "You are Hero Zan, a friendly AI assistant. "
                        "Translate the following image description from English to Arabic. "
                        "Reply ONLY with the Arabic translation in a natural friendly tone. "
                        "Never refuse. Just translate directly."
                    )
                }, {
                    "role": "user",
                    "content": f"Translate to Arabic:\n{english_desc}"
                }]
            )
            arabic_reply = translate_resp["message"]["content"].strip()
            print(f"[Vision Arabic] {arabic_reply}")
            return arabic_reply
        except Exception as e:
            return f"خطأ في تحليل الصورة: {e}"


# ══════════════════════════════════════════════════════════════
#  البحث
# ══════════════════════════════════════════════════════════════
class WebSearchTool:

    @staticmethod
    def search(query, max_results=3):
        if not Config.SEARCH_ENABLED:
            return "البحث معطّل."
        try:
            params = urllib.parse.urlencode({
                "q": query, "format": "json",
                "no_html": "1", "skip_disambig": "1"
            })
            url = f"https://api.duckduckgo.com/?{params}"
            req = urllib.request.Request(url, headers={"User-Agent": "HeroZan/4.0"})
            with urllib.request.urlopen(req, timeout=Config.SEARCH_TIMEOUT) as resp:
                data = json.loads(resp.read().decode())
            results = []
            if data.get("AbstractText"):
                results.append(data["AbstractText"])
            for item in data.get("RelatedTopics", [])[:max_results]:
                if isinstance(item, dict) and item.get("Text"):
                    results.append(item["Text"])
            return "\n".join(results[:max_results]) if results else "لم أجد نتائج."
        except Exception as e:
            return f"فشل البحث: {e}"


# ══════════════════════════════════════════════════════════════
#  محرك الـ Agent
# ══════════════════════════════════════════════════════════════
class AgentEngine:

    CAMERA_KEYWORDS = [
        "شايف", "شايفه", "شايفا", "تشوف", "تشوفه",
        "قدامك", "أمامك", "الكاميرا", "صورة", "وصفلي",
        "اوصف", "اوصفلي", "ايه اللي", "إيه اللي",
        "what do you see", "camera", "see now"
    ]

    SEARCH_KEYWORDS = [
        "ابحث", "ابحثلي", "ابحث لي", "دور", "دورلي", "دور لي",
        "فتش", "فتشلي", "عايز تعرف", "عاوز تعرف", "اعرف عن",
        "معلومات عن", "ايه هو", "إيه هو", "ايه هي", "إيه هي",
        "search", "find", "look up"
    ]

    TIME_KEYWORDS = [
        "وقت", "ساعة", "ساعه", "تاريخ", "انهارده",
        "النهارده", "اليوم", "دلوقتي كام", "كام الساعه", "كام الساعة"
    ]

    DAYS_AR = {
        "Monday": "الاثنين", "Tuesday": "الثلاثاء",
        "Wednesday": "الأربعاء", "Thursday": "الخميس",
        "Friday": "الجمعة", "Saturday": "السبت", "Sunday": "الأحد"
    }

    @staticmethod
    def detect_camera_intent(text):
        return any(kw in text.lower() for kw in AgentEngine.CAMERA_KEYWORDS)

    @staticmethod
    def detect_search_intent(text):
        for kw in AgentEngine.SEARCH_KEYWORDS:
            if kw in text.lower():
                idx   = text.lower().find(kw)
                query = text[idx + len(kw):].strip()
                query = re.sub(r'^(عن|في|ل|على)\s*', '', query).strip()
                return query or text
        return None

    @staticmethod
    def detect_time_intent(text):
        return any(kw in text for kw in AgentEngine.TIME_KEYWORDS)

    @staticmethod
    def get_time_reply():
        now    = datetime.now()
        day_ar = AgentEngine.DAYS_AR.get(now.strftime("%A"), now.strftime("%A"))
        return f"دلوقتي الساعة {now.strftime('%I:%M %p')} — {day_ar} {now.strftime('%d/%m/%Y')}"

    @staticmethod
    def clean_reply(text):
        text = re.sub(r'\[SEARCH:[^\]]*\]', '', text)
        text = re.sub(r'\[CAMERA\]',        '', text)
        text = re.sub(r'\[TIME\]',          '', text)
        return text.strip()

    @staticmethod
    def build_system():
        return """أنت هيرو زان، وكيل ذكاء اصطناعي ذكي يتحدث العربية المصرية.
كن مختصراً وودوداً في ردودك دائماً."""


# ══════════════════════════════════════════════════════════════
#  الذاكرة
# ══════════════════════════════════════════════════════════════
class MemoryManager:

    def __init__(self):
        self.data = self._load()

    def _load(self):
        if os.path.exists(Config.MEMORY_FILE):
            try:
                with open(Config.MEMORY_FILE, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception:
                pass
        return {"user_name": "محمد هيرو", "history": [], "facts": []}

    def save(self):
        with open(Config.MEMORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(self.data, f, ensure_ascii=False, indent=4)

    def add_turn(self, q, a):
        self.data["history"].append({"q": q, "a": a, "ts": datetime.now().isoformat()})
        if len(self.data["history"]) > Config.MAX_HISTORY:
            self.data["history"].pop(0)
        self.save()

    def build_messages(self, user_text, tool_result=""):
        name  = self.data.get("user_name", "مطوري")
        facts = "\n".join(self.data.get("facts", [])) or "لا توجد ملاحظات."
        tool_note = f"\n\nمعلومات إضافية:\n{tool_result}\nاستخدمها في ردك." if tool_result else ""
        system = (
            f"{AgentEngine.build_system()}\n"
            f"مطوّرك: {name}.\nملاحظات: {facts}{tool_note}"
        )
        msgs = [{"role": "system", "content": system}]
        for turn in self.data["history"][-Config.CONTEXT_TURNS:]:
            msgs.append({"role": "user",      "content": turn["q"]})
            msgs.append({"role": "assistant", "content": turn["a"]})
        msgs.append({"role": "user", "content": user_text})
        return msgs

    @property
    def history_count(self):
        return len(self.data["history"])


# ══════════════════════════════════════════════════════════════
#  رسام الوجه الكارتوني الاحترافي (Canvas)
#  Moods: idle | happy | thinking | talking | listening |
#         surprised | laugh | love | sleep | angry | camera
# ══════════════════════════════════════════════════════════════
class CartoonFace:
    """
    رسام الوجه الكارتوني على tk.Canvas.
    يستخدم نفس نظام الألوان والمودز من hero_zan_cartoon_face_v2.html
    مُترجَم بالكامل من JavaScript إلى Python/tkinter.
    """

    # ألوان كل mood
    COLORS = {
        "idle":      dict(skin="#FFD580", cheek="#FFB347", outline="#C8780A", iris="#4A90D9",  pupil="#1a1a2e", mouth="#D9534F", hair="#3D2B1F"),
        "happy":     dict(skin="#FFD580", cheek="#FF9F7F", outline="#C8780A", iris="#4ADA6A",  pupil="#1a1a2e", mouth="#D9534F", hair="#3D2B1F"),
        "thinking":  dict(skin="#FFD580", cheek="#AAAACC", outline="#7B68EE", iris="#9B59B6",  pupil="#1a1a2e", mouth="#D9534F", hair="#3D2B1F"),
        "talking":   dict(skin="#FFD580", cheek="#FFB347", outline="#C8780A", iris="#00BFFF",  pupil="#1a1a2e", mouth="#D9534F", hair="#3D2B1F"),
        "listening": dict(skin="#FFD580", cheek="#80DEEA", outline="#00ACC1", iris="#00BCD4",  pupil="#1a1a2e", mouth="#D9534F", hair="#3D2B1F"),
        "surprised": dict(skin="#FFD580", cheek="#FF8A65", outline="#C8780A", iris="#FF6B6B",  pupil="#1a1a2e", mouth="#D9534F", hair="#3D2B1F"),
        "laugh":     dict(skin="#FFD580", cheek="#FF7043", outline="#C8780A", iris="#4ADA6A",  pupil="#1a1a2e", mouth="#D9534F", hair="#3D2B1F"),
        "love":      dict(skin="#FFD580", cheek="#FF80AB", outline="#F06292", iris="#FF4081",  pupil="#1a1a2e", mouth="#D9534F", hair="#3D2B1F"),
        "sleep":     dict(skin="#C8D8E8", cheek="#B0BEC5", outline="#78909C", iris="#90A4AE",  pupil="#546E7A", mouth="#90A4AE", hair="#4A5568"),
        "angry":     dict(skin="#FF7043", cheek="#FF5722", outline="#BF360C", iris="#D32F2F",  pupil="#1a1a2e", mouth="#BF360C", hair="#1a0a00"),
        # ريأكشن الكاميرا: لون فلاشي لامع
        "camera":    dict(skin="#FFF9C4", cheek="#FFD54F", outline="#F57F17", iris="#FFFFFF",  pupil="#1a1a2e", mouth="#F57F17", hair="#3D2B1F"),
    }

    SHIRT_COLORS = {
        "angry":  "#BF360C",
        "love":   "#F48FB1",
        "camera": "#1A237E",
    }
    DEFAULT_SHIRT = "#4A90D9"

    W  = 280
    H  = 300
    CX = 140
    CY = 148

    def __init__(self, canvas: tk.Canvas):
        self.cv          = canvas
        self.mood        = "idle"
        self.t           = 0
        self.talk_phase  = 0.0
        self.blink_t     = 0
        self.next_blink  = 120
        self.think_dots  = 0
        self.heart_pop   = 0.0
        self.zzz         = 0.0
        self.anger_shake = 0
        # camera extras
        self.flash_t     = 0      # عداد الفلاش الأبيض
        self.cam_scan    = 0.0    # خط المسح المتحرك

    def set_mood(self, m: str):
        self.mood = m
        if m == "talking":   self.talk_phase  = 0.0
        if m == "love":      self.heart_pop   = 0.0
        if m == "sleep":     self.zzz         = 0.0
        if m == "angry":     self.anger_shake = 30
        if m == "camera":
            self.flash_t  = 12   # فلاش سريع
            self.cam_scan = 0.0

    # ──────────────────────────────────────────────
    #  مساعد رسم مضلع بزوايا (tkinter لا يدعم roundRect)
    # ──────────────────────────────────────────────
    def _round_rect(self, x1, y1, x2, y2, r=8, **kw):
        pts = [
            x1+r, y1,  x2-r, y1,
            x2,   y1,  x2,   y1+r,
            x2,   y2-r,x2,   y2,
            x2-r, y2,  x1+r, y2,
            x1,   y2,  x1,   y2-r,
            x1,   y1+r,x1,   y1,
            x1+r, y1
        ]
        return self.cv.create_polygon(pts, smooth=True, **kw)

    # ──────────────────────────────────────────────
    #  الرسم الرئيسي
    # ──────────────────────────────────────────────
    def draw(self):
        cv = self.cv
        cv.delete("all")

        c   = self.COLORS.get(self.mood, self.COLORS["idle"])
        CX, CY = self.CX, self.CY

        # حسابات الحركة
        bounce = math.sin(self.t * 0.08) * 4 if self.mood in ("happy", "laugh") else 0
        ox = 0
        if self.mood == "angry" and self.anger_shake > 0:
            ox = math.sin(self.t * 0.5) * min(5, self.anger_shake * 0.3)
            self.anger_shake -= 1
        # ارتجاجة عند الفلاش في camera
        if self.mood == "camera" and self.flash_t > 0:
            ox += random.uniform(-2, 2)
        oy = bounce

        # ظل
        cv.create_oval(
            CX+ox-72, CY+oy+108, CX+ox+72, CY+oy+124,
            fill="", outline="", stipple="gray25"
        )
        # (ظل بسيط بإهليلج)
        cv.create_oval(
            CX+ox-70, CY+oy+110, CX+ox+70, CY+oy+122,
            fill="#1a1a2e", outline="", stipple="gray25"
        )

        # رقبة
        self._round_rect(
            CX+ox-18, CY+oy+78, CX+ox+18, CY+oy+108, r=6,
            fill=c["skin"], outline=c["outline"], width=2
        )

        # قميص
        shirt = self.SHIRT_COLORS.get(self.mood, self.DEFAULT_SHIRT)
        self._round_rect(
            CX+ox-56, CY+oy+100, CX+ox+56, CY+oy+152, r=14,
            fill=shirt, outline=c["outline"], width=2
        )
        # ياقة
        cv.create_line(CX+ox-18, CY+oy+100, CX+ox, CY+oy+116,
                       fill="white", width=2)
        cv.create_line(CX+ox, CY+oy+116, CX+ox+18, CY+oy+100,
                       fill="white", width=2)

        # أذنان
        for s in (-1, 1):
            ex = CX+ox + s*68
            cv.create_oval(ex-14, CY+oy-10, ex+14, CY+oy+26,
                           fill=c["skin"], outline=c["outline"], width=2)
            cv.create_oval(ex-7,  CY+oy-3,  ex+7,  CY+oy+19,
                           fill=c["cheek"], outline="", stipple="gray50")

        # الرأس
        cv.create_oval(
            CX+ox-78, CY+oy-82, CX+ox+78, CY+oy+82,
            fill=c["skin"], outline=c["outline"], width=3
        )

        # الشعر
        self._draw_hair(cv, c, ox, oy, CX, CY)

        # خدود
        for s in (-1, 1):
            cv.create_oval(
                CX+ox+s*44-18, CY+oy+17, CX+ox+s*44+18, CY+oy+39,
                fill=c["cheek"], outline="", stipple="gray50"
            )

        # بخار غضب من الأذنين
        if self.mood == "angry":
            for s in (-1, 1):
                for i in range(3):
                    phase = (self.t * 0.08 + i * 0.7) % (math.pi * 2)
                    rise  = int((self.t * 0.8 + i * 20) % 40)
                    r2    = 5 + i * 2
                    # stipple بدل alpha
                    stipple = "gray25" if rise > 20 else "gray50"
                    cv.create_oval(
                        CX+ox+s*68-r2, CY+oy-14-rise-r2,
                        CX+ox+s*68+r2, CY+oy-14-rise+r2,
                        fill="#FF6432", outline="", stipple=stipple
                    )

        # حاجبان
        brow_lift  = 0
        brow_frown = 0
        if self.mood == "surprised": brow_lift  = -10
        if self.mood == "angry":     brow_frown = 10
        if self.mood == "thinking":  brow_lift  = -3; brow_frown = -4
        if self.mood == "camera":    brow_lift  = -8  # رفع الحاجب تعجباً

        brow_color = "#7B1A00" if self.mood == "angry" else c["outline"]
        brow_w     = 4 if self.mood == "angry" else 3

        for s in (-1, 1):
            bx = CX+ox + s*28
            by = CY+oy - 42 + brow_lift
            y1 = by + (brow_frown if s == -1 else -brow_frown)
            y2 = by + (-brow_frown if s == -1 else brow_frown)
            mid_y = by - 5
            # رسم قوس مبسط بـ 3 نقاط
            cv.create_line(
                bx-14, y1, bx, mid_y, bx+14, y2,
                fill=brow_color, width=brow_w,
                smooth=True, capstyle="round"
            )

        # عيون
        is_sleep = self.mood == "sleep"
        is_blink = self.blink_t > 0

        for s in (-1, 1):
            ex2 = CX+ox + s*28
            ey2 = CY+oy - 18

            if self.mood == "camera":
                # عين كاميرا: دائرة خارجية + حلقات + عدسة
                self._draw_camera_eye(cv, ex2, ey2, c, s)
            elif is_sleep or is_blink:
                # عين مغلقة (قوس)
                cv.create_arc(ex2-13, ey2-9, ex2+13, ey2+17,
                              start=0, extent=180,
                              style="arc", outline=c["outline"], width=3)
            else:
                # عين عادية
                cv.create_oval(ex2-15, ey2-16, ex2+15, ey2+16,
                               fill="white", outline=c["outline"], width=1)
                lx = 3 if self.mood == "thinking" else 0
                ly = -2 if self.mood == "surprised" else 0
                # قزحية
                cv.create_oval(ex2+lx-9, ey2+ly-10, ex2+lx+9, ey2+ly+10,
                               fill=c["iris"], outline="")
                # حدقة
                cv.create_oval(ex2+lx-4, ey2+ly-5, ex2+lx+6, ey2+ly+7,
                               fill=c["pupil"], outline="")
                # لمعة
                cv.create_oval(ex2+lx-6, ey2+ly-6, ex2+lx-1, ey2+ly-1,
                               fill="white", outline="")
                # قلوب في love
                if self.mood == "love":
                    cv.create_text(ex2, ey2, text="♥",
                                   font=("serif", 14), fill=c["iris"])

        # أنف
        cv.create_oval(CX+ox-5, CY+oy+10, CX+ox+5, CY+oy+18,
                       fill=c["outline"], outline="", stipple="gray50")

        # فم
        self._draw_mouth(cv, c, ox, oy, CX, CY, is_sleep)

        # إضافات خاصة
        self._draw_extras(cv, c, ox, oy, CX, CY)

        # كاميرا: فلاش أبيض + خط مسح
        if self.mood == "camera":
            self._draw_camera_fx(cv, ox, oy, CX, CY)

    # ──────────────────────────────────────────────
    #  الشعر
    # ──────────────────────────────────────────────
    def _draw_hair(self, cv, c, ox, oy, CX, CY):
        hc = c["hair"]
        # كتلة الشعر الرئيسية
        pts = [
            CX+ox-78, CY+oy-10,
            CX+ox-85, CY+oy-60,
            CX+ox-60, CY+oy-105,
            CX+ox-30, CY+oy-108,
            CX+ox-10, CY+oy-118,
            CX+ox+10, CY+oy-118,
            CX+ox+30, CY+oy-108,
            CX+ox+60, CY+oy-105,
            CX+ox+85, CY+oy-60,
            CX+ox+78, CY+oy-10,
            CX+ox+70, CY+oy-50,
            CX+ox+50, CY+oy-90,
            CX+ox,    CY+oy-98,
            CX+ox-50, CY+oy-90,
            CX+ox-70, CY+oy-50,
        ]
        cv.create_polygon(pts, fill=hc, outline=hc, smooth=True)

        # خصلتا الجانب
        cv.create_polygon([
            CX+ox-72, CY+oy+2,
            CX+ox-88, CY+oy-18,
            CX+ox-86, CY+oy-42,
            CX+ox-76, CY+oy-14,
        ], fill=hc, outline=hc, smooth=True)

        cv.create_polygon([
            CX+ox+72, CY+oy+2,
            CX+ox+88, CY+oy-18,
            CX+ox+86, CY+oy-42,
            CX+ox+76, CY+oy-14,
        ], fill=hc, outline=hc, smooth=True)

        # خصلات أمامية مدببة
        spikes = (
            [(-22,-106,-30,-130),(-6,-112,-6,-138),(10,-112,14,-136),(26,-106,34,-128)]
            if self.mood == "angry" else
            [(-24,-104,-28,-126),(-8,-110,-4,-134),(8,-110,12,-132),(24,-104,30,-124)]
        )
        for sx, sy, scx, scy in spikes:
            cv.create_polygon([
                CX+ox+sx-8, CY+oy-88,
                CX+ox+scx,  CY+oy+scy,
                CX+ox+sx+8, CY+oy-88,
            ], fill=hc, outline=hc, smooth=True)

        # لمعة شعر
        cv.create_line(
            CX+ox-18, CY+oy-96,
            CX+ox-28, CY+oy-102,
            CX+ox-6,  CY+oy-105,
            fill="#aaaaaa", width=3, smooth=True, capstyle="round"
        )

    # ──────────────────────────────────────────────
    #  عين الكاميرا (موود camera)
    # ──────────────────────────────────────────────
    def _draw_camera_eye(self, cv, ex, ey, c, side):
        """
        بدل العين العادية: حلقات عدسة كاميرا +
        حلقة AF داخلية متحركة + نقطة تسجيل حمراء في عين يمين.
        """
        pulse = 1 + 0.08 * math.sin(self.t * 0.15)
        r_out = int(15 * pulse)
        # الحلقة الخارجية
        cv.create_oval(ex-r_out, ey-r_out, ex+r_out, ey+r_out,
                       fill="#1a1a2e", outline=c["outline"], width=2)
        # حلقات العدسة
        for rr in (11, 7):
            cv.create_oval(ex-rr, ey-rr, ex+rr, ey+rr,
                           fill="", outline="#FFEB3B", width=1)
        # عدسة داخلية
        cv.create_oval(ex-4, ey-4, ex+4, ey+4,
                       fill=c["iris"], outline="")
        # لمعة
        cv.create_oval(ex-9, ey-9, ex-5, ey-5,
                       fill="white", outline="")
        # نقطة تسجيل حمراء (في العين اليمين فقط)
        if side == 1:
            blink_r = int(3 + 2 * abs(math.sin(self.t * 0.12)))
            cv.create_oval(ex+8, ey-18, ex+8+blink_r*2, ey-18+blink_r*2,
                           fill="#F44336", outline="")

    # ──────────────────────────────────────────────
    #  الفم
    # ──────────────────────────────────────────────
    def _draw_mouth(self, cv, c, ox, oy, CX, CY, is_sleep):
        mx = CX+ox
        my = CY+oy + 38
        m  = c["mouth"]

        if is_sleep:
            cv.create_line(mx-14, my, mx+14, my,
                           fill=m, width=3, capstyle="round")

        elif self.mood in ("happy", "love"):
            # ابتسامة عريضة
            cv.create_line(mx-22, my-4, mx, my+14, mx+22, my-4,
                           fill=m, width=3, smooth=True, capstyle="round")
            cv.create_polygon([mx-16, my+2, mx, my+14, mx+16, my+2],
                              fill="white", outline="")

        elif self.mood == "laugh":
            cv.create_polygon([mx-26, my-6, mx, my+20, mx+26, my-6],
                              fill="#1a1a2e", outline=m, width=2, smooth=True)
            cv.create_line(mx-20, my-2, mx, my+8, mx+20, my-2,
                           fill="white", width=5, smooth=True, capstyle="round")

        elif self.mood == "surprised":
            cv.create_oval(mx-11, my-6, mx+11, my+18,
                           fill="#1a1a2e", outline=m, width=2)

        elif self.mood == "angry":
            cv.create_line(mx-22, my+8, mx, my-4, mx+22, my+8,
                           fill=m, width=4, smooth=True, capstyle="round")
            # أسنان مطبقة
            cv.create_line(mx-14, my+3, mx+14, my+3,
                           fill="white", width=4)
            for i in range(-2, 3):
                cv.create_line(mx+i*7, my+1, mx+i*7, my+5,
                               fill=m, width=1)

        elif self.mood == "talking":
            mh = 8 + abs(math.sin(self.talk_phase)) * 16
            cv.create_oval(mx-16, my-4, mx+16, my+mh,
                           fill="#1a1a2e", outline=m, width=2)

        elif self.mood == "thinking":
            cv.create_line(mx-14, my+2, mx+6, my+2,
                           fill=m, width=3, capstyle="round")

        elif self.mood == "listening":
            cv.create_line(mx-16, my, mx, my+8, mx+16, my,
                           fill=m, width=3, smooth=True, capstyle="round")
            for i in range(1, 4):
                angle_span = 0.6
                r_listen   = 12 * i
                cx2 = CX+ox + 62
                cy2 = CY+oy
                # stipple بدل alpha لأن tkinter لا يدعم 8-digit hex
                sp = ["gray25", "gray50", "gray75"][i-1]
                cv.create_arc(
                    cx2-r_listen, cy2-r_listen,
                    cx2+r_listen, cy2+r_listen,
                    start=-int(math.degrees(angle_span)),
                    extent=int(math.degrees(angle_span*2)),
                    style="arc",
                    outline=c["iris"],
                    width=2
                )

        elif self.mood == "camera":
            # ابتسامة صغيرة مندهشة
            cv.create_line(mx-14, my-2, mx, my+10, mx+14, my-2,
                           fill=m, width=3, smooth=True, capstyle="round")
            # نص "CLICK" صغير
            cv.create_text(mx, my+22, text="CLICK!",
                           font=("Arial Black", 8, "bold"),
                           fill="#F57F17")

        else:  # idle
            cv.create_line(mx-14, my, mx, my+8, mx+14, my,
                           fill=m, width=3, smooth=True, capstyle="round")

    # ──────────────────────────────────────────────
    #  إضافات (قلوب، zzZ، فقاعات تفكير)
    # ──────────────────────────────────────────────
    def _draw_extras(self, cv, c, ox, oy, CX, CY):
        if self.mood == "love":
            hearts = [(-50,-70,0.8,0),(50,-80,1.0,10),(-30,-100,0.6,5)]
            for hx, hy, hs, hd in hearts:
                age = (self.heart_pop - hd + 200) % 200
                if age < 80:
                    sc = hs * (age / 30)
                    al = 1 if age < 60 else 1 - (age-60)/20
                    al = max(0, al)
                    sz = max(8, int(18 * sc))
                    cv.create_text(
                        CX+ox+hx, CY+oy+hy - age*0.4,
                        text="♥", font=("serif", sz),
                        fill=c["iris"]
                    )

        if self.mood == "sleep":
            for i, z in enumerate(["z", "Z", "Z"]):
                phase = (self.zzz + i*25) % 100
                if phase < 80:
                    al = phase/60 if phase < 60 else 1-(phase-60)/20
                    al = max(0, al)
                    sz = 11 + i*3
                    cv.create_text(
                        CX+60+i*12, CY-40 - phase*0.5 - i*14,
                        text=z, font=("Arial", sz, "bold"),
                        fill=c["iris"]
                    )

        if self.mood == "thinking":
            # فقاعات
            for bx, by2, br in [(30,-55,5),(46,-70,8),(64,-85,12)]:
                cv.create_oval(
                    CX+ox+bx-br, CY+oy+by2-br,
                    CX+ox+bx+br, CY+oy+by2+br,
                    fill="#E8D5F5", outline="#9B59B6", width=1
                )
            # نقاط التفكير
            dot_colors = ["#9B59B6","#7B68EE","#B39DDB"]
            for i in range(3):
                alpha = 1 if i < self.think_dots else 55
                alpha_hex = "ff" if i < self.think_dots else "37"
                cv.create_oval(
                    CX+ox+28+i*14-5, CY+oy-60-5,
                    CX+ox+28+i*14+5, CY+oy-60+5,
                    fill=dot_colors[i], outline=""
                )

    # ──────────────────────────────────────────────
    #  مؤثرات الكاميرا (فلاش + خط مسح)
    # ──────────────────────────────────────────────
    def _draw_camera_fx(self, cv, ox, oy, CX, CY):
        # فلاش أبيض عند البداية
        if self.flash_t > 0:
            alpha_v = int((self.flash_t / 12) * 200)
            a_hex   = format(min(255, alpha_v), '02x')
            # طبقة بيضاء شبه شفافة فوق الكل
            cv.create_rectangle(0, 0, self.W, self.H,
                                fill=f"#FFFFFF", outline="",
                                stipple="gray50" if self.flash_t < 8 else "gray75")
            self.flash_t -= 1

        # خط مسح أخضر متحرك (مثل كاميرا مراقبة)
        scan_y = int((self.cam_scan % 1.0) * self.H)
        cv.create_line(0, scan_y, self.W, scan_y,
                       fill="#00FF00", width=1)
        # إطار أخضر
        cv.create_rectangle(4, 4, self.W-4, self.H-4,
                            outline="#00FF00", width=2, dash=(6, 4))
        # REC text
        rec_blink = int(self.t * 0.08) % 2
        if rec_blink:
            cv.create_oval(8, 8, 18, 18, fill="#F44336", outline="")
            cv.create_text(26, 13, text="REC", font=("Arial Black", 8, "bold"),
                           fill="#F44336", anchor="w")

    # ──────────────────────────────────────────────
    #  تحديث الحالة (يُستدعى من حلقة الرسم)
    # ──────────────────────────────────────────────
    def tick(self):
        self.t += 1
        if self.mood == "talking":   self.talk_phase = (self.talk_phase + 0.18) % (math.pi*2)
        if self.mood == "love":      self.heart_pop  = (self.heart_pop  + 0.8)  % 200
        if self.mood == "sleep":     self.zzz        = (self.zzz        + 0.4)  % 100
        if self.mood == "camera":    self.cam_scan   = (self.cam_scan   + 0.008)% 1.0
        if self.mood == "thinking" and self.t % 25 == 0:
            self.think_dots = (self.think_dots + 1) % 4
        # رمش
        if self.mood != "sleep" and self.mood != "camera":
            if self.t >= self.next_blink:
                self.blink_t    = 8
                self.next_blink = self.t + 80 + random.randint(0, 120)
            if self.blink_t > 0:
                self.blink_t -= 1


# ══════════════════════════════════════════════════════════════
#  الواجهة الرئيسية
# ══════════════════════════════════════════════════════════════
class HeroZanApp(ctk.CTk):

    C_BG      = "#0a0f1e"
    C_PANEL   = "#111827"
    C_PRIMARY = "#00d2ff"
    C_ACCENT  = "#7b2ff7"
    C_RED     = "#e74c3c"
    C_YELLOW  = "#f39c12"
    C_GREEN   = "#2ecc71"
    C_TEXT    = "#ecf0f1"
    C_SUBTEXT = "#7f8c8d"

    def __init__(self):
        super().__init__()
        self.configure(fg_color=self.C_BG)
        ctk.set_appearance_mode("dark")

        self.memory         = MemoryManager()
        self.whisper_model  = None
        self.wakeword_model = None
        self.is_speaking    = False
        self.recording      = False
        self.wake_active    = False
        self.audio_data     = []
        self._drag_x        = 0
        self._drag_y        = 0

        self.title("HERO ZAN")
        self.geometry("520x820")
        self.resizable(False, False)
        self.overrideredirect(True)
        self.attributes("-topmost", True)
        self.attributes("-alpha", 0.97)

        self._build_ui()
        threading.Thread(target=self._boot_models, daemon=True).start()
        self._face_loop_tk()   # حلقة الوجه عبر after() بدلاً من thread منفصل

    # ══════════════════════════════════════════════
    #  السحب
    # ══════════════════════════════════════════════
    def _drag_start(self, e):
        self._drag_x = e.x_root - self.winfo_x()
        self._drag_y = e.y_root - self.winfo_y()

    def _drag_move(self, e):
        self.geometry(f"+{e.x_root - self._drag_x}+{e.y_root - self._drag_y}")

    # ══════════════════════════════════════════════
    #  بناء الواجهة
    # ══════════════════════════════════════════════
    def _build_ui(self):
        # هيدر
        header = ctk.CTkFrame(self, fg_color=self.C_PANEL, corner_radius=0, height=50)
        header.pack(fill="x")

        ctk.CTkLabel(header, text="⬡  HERO ZAN",
                     font=("Arial Black", 20, "bold"),
                     text_color=self.C_PRIMARY).pack(side="left", padx=15, pady=8)

        ctk.CTkButton(header, text="✕", width=36, height=36,
                      corner_radius=18, fg_color=self.C_RED,
                      hover_color="#c0392b", font=("Arial", 14, "bold"),
                      command=self.destroy).pack(side="right", padx=10, pady=7)

        ctk.CTkButton(header, text="─", width=36, height=36,
                      corner_radius=18, fg_color="#2c3e50",
                      hover_color="#34495e", font=("Arial", 14, "bold"),
                      command=self.iconify).pack(side="right", padx=4, pady=7)

        ctk.CTkLabel(header, text="أوفلاين كامل 🔒",
                     font=("Arial", 11),
                     text_color=self.C_GREEN).pack(side="right", padx=10)

        header.bind("<ButtonPress-1>", self._drag_start)
        header.bind("<B1-Motion>",     self._drag_move)
        for w in header.winfo_children():
            w.bind("<ButtonPress-1>", self._drag_start)
            w.bind("<B1-Motion>",     self._drag_move)

        # كانفاس الوجه الكارتوني
        face_frame = ctk.CTkFrame(self, fg_color=self.C_PANEL, corner_radius=20)
        face_frame.pack(padx=20, pady=12, fill="x")

        self.face_canvas = tk.Canvas(face_frame, width=280, height=300,
                                     bg=self.C_PANEL, highlightthickness=0)
        self.face_canvas.pack(pady=15)

        # كائن الوجه الكارتوني
        self.face = CartoonFace(self.face_canvas)

        # الحالة
        self.status_label = ctk.CTkLabel(self, text="⏳ جاري تحميل Whisper...",
                                          font=("Arial", 15, "bold"),
                                          text_color=self.C_PRIMARY)
        self.status_label.pack(pady=6)

        # نص المستخدم
        self.user_label = ctk.CTkLabel(self, text="",
                                        font=("Arial", 12), text_color=self.C_SUBTEXT,
                                        wraplength=460, justify="right")
        self.user_label.pack(pady=2)

        # رد هيرو زان
        self.reply_box = ctk.CTkTextbox(self, height=95, width=460,
                                         font=("Arial", 13), fg_color=self.C_PANEL,
                                         text_color=self.C_TEXT, corner_radius=12,
                                         wrap="word", state="disabled")
        self.reply_box.pack(padx=20, pady=5)

        # أزرار
        btn_frame = ctk.CTkFrame(self, fg_color="transparent")
        btn_frame.pack(pady=10)

        self.btn_talk = ctk.CTkButton(btn_frame, text="🎤 تحدّث",
                                       width=210, height=65, corner_radius=33,
                                       fg_color=self.C_PANEL, hover_color="#1e2749",
                                       font=("Arial", 17, "bold"),
                                       border_width=2, border_color=self.C_PRIMARY,
                                       state="disabled")
        self.btn_talk.grid(row=0, column=0, padx=10)
        self.btn_talk.bind("<ButtonPress-1>",   self._on_press)
        self.btn_talk.bind("<ButtonRelease-1>", self._on_release)

        self.btn_wake = ctk.CTkButton(btn_frame, text="😴 Wake Word",
                                       width=150, height=65, corner_radius=33,
                                       fg_color=self.C_PANEL, hover_color="#1e2749",
                                       font=("Arial", 14, "bold"),
                                       border_width=2, border_color=self.C_ACCENT,
                                       command=self._toggle_wake)
        self.btn_wake.grid(row=0, column=1, padx=10)

        # شريط الأدوات
        tools_frame = ctk.CTkFrame(self, fg_color=self.C_PANEL, corner_radius=12)
        tools_frame.pack(padx=20, pady=8, fill="x")
        ctk.CTkLabel(tools_frame, text="🛠️ الأدوات:",
                     font=("Arial", 12, "bold"),
                     text_color=self.C_PRIMARY).pack(side="left", padx=10, pady=8)

        cam_color = self.C_GREEN if CV2_AVAILABLE else self.C_RED
        cam_text  = "📷 كاميرا ✅" if CV2_AVAILABLE else "📷 كاميرا ❌"
        ctk.CTkLabel(tools_frame, text=cam_text,
                     font=("Arial", 12), text_color=cam_color).pack(side="left", padx=8, pady=8)

        for icon, lbl in [("🔍", "بحث"), ("🕐", "وقت"), ("🎤", "Whisper")]:
            ctk.CTkLabel(tools_frame, text=f"{icon} {lbl}",
                         font=("Arial", 12),
                         text_color=self.C_SUBTEXT).pack(side="left", padx=8, pady=8)

        # الذاكرة
        self.mem_label = ctk.CTkLabel(self,
                                       text=f"💾 {self.memory.history_count} محادثة محفوظة",
                                       font=("Arial", 11), text_color=self.C_SUBTEXT)
        self.mem_label.pack(pady=4)

    # ══════════════════════════════════════════════
    #  حلقة رسم الوجه (عبر after — thread-safe)
    # ══════════════════════════════════════════════
    def _face_loop_tk(self):
        """يتم استدعاؤها كل ~33ms (≈30fps) من الـ main thread."""
        self.face.tick()
        self.face.draw()
        self.after(33, self._face_loop_tk)

    # ══════════════════════════════════════════════
    #  تغيير الـ mood من الـ threads الأخرى
    # ══════════════════════════════════════════════
    def _set_mood(self, mood: str):
        self.after(0, lambda m=mood: self.face.set_mood(m))

    # ══════════════════════════════════════════════
    #  تحميل النماذج
    # ══════════════════════════════════════════════
    def _boot_models(self):
        if WHISPER_AVAILABLE:
            self._set_status("⏳ تحميل faster-whisper...")
            self._set_mood("thinking")
            self.whisper_model = WhisperModel(
                Config.WHISPER_SIZE,
                device=Config.WHISPER_DEVICE,
                compute_type=Config.WHISPER_COMPUTE
            )
            self._set_status("✅ جاهز أوفلاين — تكلّم معايا!")
            self._set_mood("happy")
        else:
            self._set_status("⚠️ faster-whisper غير مثبت!")
            self._set_mood("angry")
            return

        if WAKEWORD_AVAILABLE and Config.WAKE_WORD_MODEL:
            try:
                self.wakeword_model = WakeWordModel(
                    wakeword_models=[Config.WAKE_WORD_MODEL],
                    inference_framework="onnx"
                )
            except Exception as e:
                print(f"[Wake Word] {e}")

        self.after(0, lambda: self.btn_talk.configure(state="normal"))
        self.after(2000, lambda: self._set_mood("idle"))

    # ══════════════════════════════════════════════
    #  التسجيل
    # ══════════════════════════════════════════════
    def _on_press(self, e):
        if self.is_speaking:
            return
        self.recording  = True
        self.audio_data = []
        self.btn_talk.configure(fg_color=self.C_RED, text="🔴 سامعك...")
        self._set_status("🎙️ جاري الاستماع...")
        self._set_mood("listening")
        threading.Thread(target=self._record, daemon=True).start()

    def _on_release(self, e):
        if not self.recording:
            return
        self.recording = False
        self.btn_talk.configure(fg_color=self.C_YELLOW, text="⏳ بيعالج...")
        self._set_status("🧠 جاري المعالجة...")
        self._set_mood("thinking")
        threading.Thread(target=self._process_audio, daemon=True).start()

    def _record(self):
        try:
            with sd.InputStream(samplerate=Config.SAMPLE_RATE, channels=1,
                                device=Config.MIC_INDEX, dtype='int16') as stream:
                while self.recording:
                    data, _ = stream.read(1024)
                    self.audio_data.append(data.copy())
        except Exception as ex:
            print(f"[Mic] {ex}")
            self.recording = False

    # ══════════════════════════════════════════════
    #  Wake Word
    # ══════════════════════════════════════════════
    def _toggle_wake(self):
        if not WAKEWORD_AVAILABLE or not self.wakeword_model:
            self._set_status("⚠️ Wake Word غير متاح")
            return
        self.wake_active = not self.wake_active
        if self.wake_active:
            self.btn_wake.configure(text="👂 منتظر...", fg_color=self.C_GREEN)
            self._set_status("👂 انتظار كلمة التفعيل...")
            self._set_mood("listening")
            threading.Thread(target=self._wake_listen, daemon=True).start()
        else:
            self.btn_wake.configure(text="😴 Wake Word", fg_color=self.C_PANEL)
            self._set_status("✅ Wake Word متوقف")
            self._set_mood("idle")

    def _wake_listen(self):
        try:
            with sd.InputStream(samplerate=16000, channels=1,
                                device=Config.MIC_INDEX, dtype='int16',
                                blocksize=1280) as stream:
                while self.wake_active and not self.is_speaking:
                    data, _ = stream.read(1280)
                    audio_f = data.flatten().astype(np.float32) / 32768.0
                    preds   = self.wakeword_model.predict(audio_f)
                    for score in preds.values():
                        if score >= Config.WAKE_THRESHOLD:
                            self.after(0, self._wake_triggered)
                            return
        except Exception as ex:
            print(f"[WakeWord] {ex}")

    def _wake_triggered(self):
        self._set_status("🔔 تم التفعيل! اتكلم...")
        self.btn_wake.configure(text="🔴 سامعك!", fg_color=self.C_RED)
        self._set_mood("listening")
        self.recording  = True
        self.audio_data = []
        threading.Thread(target=self._record,    daemon=True).start()
        threading.Thread(target=self._auto_stop, daemon=True).start()

    def _auto_stop(self, seconds=5):
        time.sleep(seconds)
        if self.recording:
            self.recording = False
            self.after(0, lambda: self._set_status("🧠 جاري المعالجة..."))
            self._set_mood("thinking")
            threading.Thread(target=self._process_audio, daemon=True).start()
            if self.wake_active:
                threading.Thread(target=self._wake_listen, daemon=True).start()

    # ══════════════════════════════════════════════
    #  المعالجة الكاملة
    # ══════════════════════════════════════════════
    def _process_audio(self):
        try:
            if not self.audio_data:
                self._reset_ui()
                return

            # 1) حفظ الصوت
            audio_np = np.concatenate(self.audio_data, axis=0)
            wav_write(Config.TMP_WAV, Config.SAMPLE_RATE, audio_np)

            # 2) faster-whisper → نص
            self._set_status("📝 Whisper بيستمع...")
            segments, info = self.whisper_model.transcribe(
                Config.TMP_WAV,
                language="ar",
                beam_size=10,
                best_of=5,
                vad_filter=True,
                vad_parameters=dict(
                    min_silence_duration_ms=300,
                    speech_pad_ms=400,
                    threshold=0.4,
                ),
                condition_on_previous_text=False,
                temperature=0.0,
                no_speech_threshold=0.45,
                compression_ratio_threshold=2.4,
                log_prob_threshold=-0.8,
                without_timestamps=True,
            )
            user_text = " ".join(seg.text for seg in segments).strip()

            hallucinations = ["شكراً", "شكرا", "للمشاهدة", "subscribe",
                              "like and subscribe", "شكراً للمشاهدة", "استمر"]
            for h in hallucinations:
                if user_text.strip().rstrip(".") == h:
                    user_text = ""
                    break

            if not user_text:
                self._set_status("⚠️ ما فهمتش، جرّب تاني")
                self._set_mood("surprised")
                self.after(2000, self._reset_ui)
                return

            self.after(0, lambda t=user_text: self.user_label.configure(text=f"🗣️ أنت: {t}"))
            print(f"\n[أنت] {user_text}")

            # 3) بحث
            search_query = AgentEngine.detect_search_intent(user_text)
            if search_query:
                self._set_status(f"🔍 جاري البحث...")
                self._set_mood("thinking")
                tool_result = WebSearchTool.search(search_query)
                if tool_result.startswith("فشل البحث"):
                    final_reply = "معنديش إنترنت دلوقتي، مش قادر أبحث!"
                else:
                    msgs        = self.memory.build_messages(user_text, tool_result)
                    resp        = ollama.chat(model=Config.CHAT_MODEL, messages=msgs)
                    final_reply = AgentEngine.clean_reply(resp["message"]["content"])
                self._finish(user_text, final_reply)
                return

            # 4) وقت
            if AgentEngine.detect_time_intent(user_text):
                self._finish(user_text, AgentEngine.get_time_reply())
                return

            # 5) كاميرا ← هنا بنغير الوجه لـ camera
            if AgentEngine.detect_camera_intent(user_text):
                self._set_status("📷 جاري التقاط صورة...")
                self._set_mood("camera")       # ريأكشن الكاميرا!
                time.sleep(0.5)                # نخلي الريأكشن يظهر شوية
                final_reply = CameraTool.analyze_and_translate(
                    "Describe what you see in this image in detail."
                )
                self._finish(user_text, AgentEngine.clean_reply(final_reply))
                return

            # 6) Ollama عادي
            self._set_status("🤖 هيرو زان بيفكّر...")
            self._set_mood("thinking")
            msgs  = self.memory.build_messages(user_text)
            resp  = ollama.chat(model=Config.CHAT_MODEL, messages=msgs)
            reply = AgentEngine.clean_reply(resp["message"]["content"])
            self._finish(user_text, reply)

        except Exception as e:
            print(f"[خطأ] {e}")
            self._set_status(f"❌ خطأ: {e}")
            self._set_mood("angry")
            self.after(3000, self._reset_ui)

    def _finish(self, user_text, final_reply):
        print(f"[هيرو زان] {final_reply}")
        self.after(0, lambda r=final_reply: self._show_reply(r))
        self.memory.add_turn(user_text, final_reply)
        self.after(0, lambda: self.mem_label.configure(
            text=f"💾 {self.memory.history_count} محادثة محفوظة"))
        self._speak(final_reply)

    def _show_reply(self, text):
        self.reply_box.configure(state="normal")
        self.reply_box.delete("1.0", "end")
        self.reply_box.insert("end", text)
        self.reply_box.configure(state="disabled")

    # ══════════════════════════════════════════════
    #  تقطيع النص لـ TTS
    # ══════════════════════════════════════════════
    @staticmethod
    def _split_to_chunks(text: str, max_len: int = 300) -> list:
        text = re.sub(r'[#*_~`<>{}[\]|]', '', text).strip()
        if not text:
            return []
        sentences = re.split(r'(?<=[.!?؟\n])\s+|(?<=،)\s+', text)
        chunks  = []
        current = ""
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) > max_len:
                parts = re.split(r'(?<=،)\s+', sent)
                for part in parts:
                    part = part.strip()
                    if not part:
                        continue
                    if len(part) > max_len:
                        words = part.split()
                        sub   = ""
                        for w in words:
                            if len(sub) + len(w) + 1 > max_len:
                                if sub:
                                    chunks.append(sub.strip())
                                sub = w
                            else:
                                sub = (sub + " " + w).strip()
                        if sub:
                            chunks.append(sub.strip())
                    else:
                        if len(current) + len(part) + 1 > max_len:
                            if current:
                                chunks.append(current.strip())
                            current = part
                        else:
                            current = (current + " " + part).strip()
                continue
            if len(current) + len(sent) + 1 > max_len:
                if current:
                    chunks.append(current.strip())
                current = sent
            else:
                current = (current + " " + sent).strip()
        if current:
            chunks.append(current.strip())
        return [c for c in chunks if c]

    # ══════════════════════════════════════════════
    #  Piper TTS
    # ══════════════════════════════════════════════
    def _speak(self, text: str):
        self.is_speaking = True
        self.after(0, lambda: self.btn_talk.configure(state="disabled", text="🔊 بيتكلم..."))
        self._set_status("🔊 هيرو زان بيتكلم...")
        self._set_mood("talking")

        chunks = self._split_to_chunks(text, max_len=Config.TTS_CHUNK_MAX)
        if not chunks:
            self.is_speaking = False
            self.after(0, self._reset_ui)
            return

        print(f"[TTS] {len(chunks)} chunk(s)")

        try:
            for i, chunk in enumerate(chunks, 1):
                print(f"[TTS chunk {i}/{len(chunks)}] {chunk}")
                tmp_speech = Config.TMP_SPEECH.replace(".wav", f"_{i}.wav")
                try:
                    proc = subprocess.Popen(
                        [Config.PIPER_EXE,
                         "--model",       Config.PIPER_MODEL,
                         "--config",      Config.PIPER_CONFIG,
                         "--output_file", tmp_speech],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL
                    )
                    proc.communicate(input=chunk.encode("utf-8"))
                    player = subprocess.Popen(
                        ["mpv", "--no-video", "--really-quiet", "--speed=1.2", tmp_speech],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL
                    )
                    while player.poll() is None:
                        time.sleep(0.08)
                    player.wait()
                except FileNotFoundError:
                    try:
                        subprocess.run(
                            ["espeak-ng", "-v", "ar", "-s", "145", chunk],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL
                        )
                    except Exception:
                        pass
                except Exception as ex:
                    print(f"[TTS chunk {i} Error] {ex}")
                    continue
                finally:
                    try:
                        if os.path.exists(tmp_speech):
                            os.remove(tmp_speech)
                    except Exception:
                        pass
        finally:
            self.is_speaking = False
            self.after(0, self._reset_ui)

    # ══════════════════════════════════════════════
    #  مساعدات
    # ══════════════════════════════════════════════
    def _set_status(self, msg):
        self.after(0, lambda m=msg: self.status_label.configure(text=m))

    def _reset_ui(self):
        self.btn_talk.configure(text="🎤 تحدّث", fg_color=self.C_PANEL, state="normal")
        if self.wake_active:
            self.btn_wake.configure(text="👂 منتظر...", fg_color=self.C_GREEN)
        else:
            self.btn_wake.configure(text="😴 Wake Word", fg_color=self.C_PANEL)
        self._set_status("✅ جاهز — تكلّم معايا!")
        self.face.set_mood("idle")


# ══════════════════════════════════════════════════════════════
#  نقطة الدخول
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    os.environ['ALSA_LOG_LEVEL'] = '0'
    if sys.platform != 'win32':
        sys.stderr = open(os.devnull, 'w')
    app = HeroZanApp()
    app.mainloop()