import asyncio
import gc
import io
import os
import re
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import fitz  # PyMuPDF
import pikepdf
import static_ffmpeg
from aiohttp import web
from PIL import Image, ImageOps
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

BOT_TOKEN = os.environ.get("BOT_TOKEN", "").strip()
OWNER_ID = int(os.environ.get("OWNER_ID", "8283878643"))
PORT = int(os.environ.get("PORT", "10000"))
MAX_PAGES_PER_JOB = 120
MAX_TARGET_BYTES = 48 * 1024 * 1024

A4_RECT = fitz.paper_rect("a4")

# Admin registry: {user_id: {"name": str, "username": str}}
ADMINS: Dict[int, Dict[str, str]] = {
    OWNER_ID: {"name": "Owner", "username": "isurajsethh"}
}


@dataclass
class UserSession:
    mode: str = "idle"
    job_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    work_dir: str = ""
    photos: List[str] = field(default_factory=list)
    pdf_path: Optional[str] = None
    target_bytes: Optional[int] = None
    img_format: str = "PNG"
    busy: bool = False
    paused: bool = False
    cancelled: bool = False
    task_name: str = "Idle"
    progress_text: str = "No active task"

    def ensure_dir(self) -> str:
        if not self.work_dir or not os.path.exists(self.work_dir):
            self.job_id = uuid.uuid4().hex[:12]
            self.work_dir = tempfile.mkdtemp(prefix=f"docbot_{self.job_id}_")
        return self.work_dir

    def cleanup(self) -> None:
        if self.work_dir and os.path.exists(self.work_dir):
            shutil.rmtree(self.work_dir, ignore_errors=True)
        self.work_dir = ""
        self.photos.clear()
        self.pdf_path = None
        self.target_bytes = None
        self.img_format = "PNG"
        self.mode = "idle"
        self.busy = False
        self.paused = False
        self.cancelled = False
        self.task_name = "Idle"
        self.progress_text = "No active task"
        gc.collect()


SESSIONS: Dict[int, UserSession] = {}


def get_session(user_id: int) -> UserSession:
    if user_id not in SESSIONS:
        SESSIONS[user_id] = UserSession()
    return SESSIONS[user_id]


def is_authorized(user_id: Optional[int]) -> bool:
    return bool(user_id and (user_id == OWNER_ID or user_id in ADMINS))


def is_owner(user_id: Optional[int]) -> bool:
    return bool(user_id and user_id == OWNER_ID)


def make_bar(current: int, total: int, width: int = 12) -> str:
    if total <= 0:
        return "░" * width
    filled = int(width * current / total)
    return "█" * filled + "░" * (width - filled)


def parse_size_to_bytes(text: str) -> Optional[int]:
    cleaned = text.strip().lower().replace(" ", "")
    if cleaned in {"skip", "default", "no", "0"}:
        return None
    m = re.fullmatch(r"(\d+(?:\.\d+)?)(kb|mb|b)?", cleaned)
    if not m:
        return -1
    val = float(m.group(1))
    unit = m.group(2) or "kb"
    mult = {"b": 1, "kb": 1024, "mb": 1024 * 1024}[unit]
    size = int(val * mult)
    if size <= 0 or size > MAX_TARGET_BYTES:
        return -1
    return size


def encode_image_bytes(im: Image.Image, fmt: str, target_bytes: Optional[int]) -> bytes:
    fmt_upper = fmt.upper()
    pil_fmt = "JPEG" if fmt_upper == "JPG" else fmt_upper
    if pil_fmt not in {"PNG", "JPEG", "WEBP", "BMP", "TIFF"}:
        pil_fmt = "PNG"

    if pil_fmt == "JPEG" and im.mode in ("RGBA", "LA", "P"):
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1] if "A" in im.getbands() else None)
        im = bg
    elif pil_fmt == "PNG" and im.mode not in ("RGB", "RGBA", "L"):
        im = im.convert("RGBA")

    if target_bytes is None:
        buf = io.BytesIO()
        kwargs = {"optimize": True}
        if pil_fmt in {"JPEG", "WEBP"}:
            kwargs["quality"] = 95
        im.save(buf, format=pil_fmt, **kwargs)
        return buf.getvalue()

    if pil_fmt in {"JPEG", "WEBP"}:
        lo, hi = 15, 96
        best: Optional[bytes] = None
        for _ in range(5):
            mid = (lo + hi) // 2
            buf = io.BytesIO()
            im.save(buf, format=pil_fmt, quality=mid, optimize=True)
            data = buf.getvalue()
            if len(data) <= target_bytes:
                best = data
                lo = mid + 1
            else:
                hi = mid - 1
        scale = 0.85
        cur = im
        while best is None and scale >= 0.35:
            cur = im.resize(
                (max(1, int(im.width * scale)), max(1, int(im.height * scale))),
                Image.Resampling.LANCZOS,
            )
            buf = io.BytesIO()
            cur.save(buf, format=pil_fmt, quality=72, optimize=True)
            if len(buf.getvalue()) <= target_bytes:
                best = buf.getvalue()
                break
            scale -= 0.15
        if best is None:
            buf = io.BytesIO()
            cur.save(buf, format=pil_fmt, quality=38, optimize=True)
            best = buf.getvalue()
        if len(best) < target_bytes and (target_bytes - len(best)) <= 2 * 1024 * 1024:
            best = best + (b"\x00" * (target_bytes - len(best)))
        return best

    buf = io.BytesIO()
    im.save(buf, format=pil_fmt, optimize=True)
    data = buf.getvalue()
    if target_bytes > len(data) and (target_bytes - len(data)) <= 2 * 1024 * 1024:
        data = data + (b"\x00" * (target_bytes - len(data)))
    return data


def adjust_image_file(img_path: str, out_path: str, fmt: str, target_bytes: Optional[int]) -> str:
    with Image.open(img_path) as im:
        im = ImageOps.exif_transpose(im)
        data = encode_image_bytes(im, fmt, target_bytes)
    with open(out_path, "wb") as f:
        f.write(data)
    return out_path


def build_a4_hd_pdf(photo_paths: List[str], out_pdf: str, target_bytes: Optional[int]) -> str:
    doc = fitz.open()
    for p in photo_paths[:MAX_PAGES_PER_JOB]:
        page = doc.new_page(width=A4_RECT.width, height=A4_RECT.height)
        page.insert_image(A4_RECT, filename=p, keep_proportion=False)
    doc.save(out_pdf, garbage=4, deflate=True)
    doc.close()

    if target_bytes is not None:
        cur_size = os.path.getsize(out_pdf)
        if cur_size > target_bytes:
            src = fitz.open(out_pdf)
            dst = fitz.open()
            for page in src:
                pix = page.get_pixmap(dpi=180, alpha=False)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=75, optimize=True)
                np = dst.new_page(width=A4_RECT.width, height=A4_RECT.height)
                np.insert_image(A4_RECT, stream=buf.getvalue(), keep_proportion=False)
            tmp_shrink = out_pdf + ".shrink.pdf"
            dst.save(tmp_shrink, garbage=4, deflate=True)
            dst.close()
            src.close()
            os.replace(tmp_shrink, out_pdf)
        elif cur_size < target_bytes and (target_bytes - cur_size) <= 15 * 1024 * 1024:
            with open(out_pdf, "ab") as f:
                f.write(b"\n% " + (b"0" * (target_bytes - cur_size - 3)))
    return out_pdf


def lock_pdf(in_pdf: str, out_pdf: str, password: str) -> str:
    with pikepdf.open(in_pdf) as pdf:
        pdf.save(out_pdf, encryption=pikepdf.Encryption(user=password, owner=password, R=6))
    return out_pdf


def unlock_pdf(in_pdf: str, out_pdf: str, password: Optional[str]) -> str:
    kwargs = {"password": password} if password else {}
    with pikepdf.open(in_pdf, **kwargs) as pdf:
        pdf.save(out_pdf)
    return out_pdf


def start_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("📸 Photo to A4 HD PDF", callback_data="mode_photo_pdf"),
                InlineKeyboardButton("🖼️ PDF to HD Photos", callback_data="mode_pdf_img"),
            ],
            [
                InlineKeyboardButton("🎵 Video to MP3", callback_data="mode_vid_mp3"),
                InlineKeyboardButton("🔄 Image Convert + Size", callback_data="mode_img_conv"),
            ],
            [
                InlineKeyboardButton("🔒 Lock PDF", callback_data="mode_lock_only"),
                InlineKeyboardButton("👥 Admins", callback_data="show_admins"),
            ],
            [
                InlineKeyboardButton("🧹 Clear Temp", callback_data="clear_all"),
            ],
        ]
    )


def batch_keyboard(count: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(f"➕ Aur Page Jode ({count})", callback_data="batch_add"),
                InlineKeyboardButton("📄 Direct PDF Banaye", callback_data="batch_done"),
            ]
        ]
    )


def lock_choice_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("🔐 PDF Lock Kare", callback_data="final_lock"),
                InlineKeyboardButton("📤 Direct PDF", callback_data="final_direct"),
            ]
        ]
    )


def img_format_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("PNG", callback_data="fmt_PNG"),
                InlineKeyboardButton("JPG", callback_data="fmt_JPG"),
                InlineKeyboardButton("JPEG", callback_data="fmt_JPEG"),
            ],
            [
                InlineKeyboardButton("WEBP", callback_data="fmt_WEBP"),
                InlineKeyboardButton("BMP", callback_data="fmt_BMP"),
                InlineKeyboardButton("TIFF", callback_data="fmt_TIFF"),
            ],
        ]
    )


def format_admins_boxes() -> List[str]:
    boxes: List[str] = []
    for idx, (uid, info) in enumerate(ADMINS.items(), start=1):
        uname = f"@{info['username']}" if info.get("username") else "N/A"
        role = "Owner" if uid == OWNER_ID else "Admin"
        boxes.append(
            f"╭─────────────────╮\n"
            f"│ <b>Serial ID:</b> #{idx} ({role})\n"
            f"│ <b>Name:</b> {info.get('name', 'User')}\n"
            f"│ <b>Username:</b> {uname}\n"
            f"│ <b>Numeric ID:</b> <code>{uid}</code>\n"
            f"╰─────────────────╯"
        )
    return boxes


async def wait_if_paused(session: UserSession) -> bool:
    while session.paused and not session.cancelled:
        await asyncio.sleep(0.5)
    return not session.cancelled


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update.effective_user.id):
        return
    session = get_session(update.effective_user.id)
    session.cleanup()
    await update.message.reply_text(
        "✨ <b>Mr. Sanskari DocBot</b>\n"
        "• <i>Photo → A4 Full-HD PDF</i> (no quality picker)\n"
        "• <i>PDF → HD Photos</i> (fast stream + live progress)\n"
        "• <i>Video → High-Quality MP3</i> (auto-clear)\n"
        "• <b>Zero-Storage:</b> <i>temp files auto-deleted after every job</i>",
        parse_mode="HTML",
        reply_markup=start_keyboard(),
    )


async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update.effective_user.id):
        return
    session = get_session(update.effective_user.id)
    state = "Paused" if session.paused else ("Running" if session.busy else "Idle")
    await update.message.reply_text(
        f"📊 <b>Status:</b> <i>{state}</i>\n"
        f"⚙️ <b>Task:</b> {session.task_name}\n"
        f"📈 <b>Detail:</b> {session.progress_text}",
        parse_mode="HTML",
    )


async def cmd_pause(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update.effective_user.id):
        return
    session = get_session(update.effective_user.id)
    if not session.busy:
        await update.message.reply_text("<i>Koi active task nahi hai.</i>", parse_mode="HTML")
        return
    session.paused = True
    await update.message.reply_text("⏸️ <b>Task paused.</b>", parse_mode="HTML")


async def cmd_resume(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update.effective_user.id):
        return
    session = get_session(update.effective_user.id)
    session.paused = False
    await update.message.reply_text("▶️ <b>Task resumed.</b>", parse_mode="HTML")


async def cmd_stop(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update.effective_user.id):
        return
    session = get_session(update.effective_user.id)
    session.cancelled = True
    session.paused = False
    await update.message.reply_text("⏹️ <b>Stopping task & clearing temp files...</b>", parse_mode="HTML")


async def cmd_addadmin(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_owner(update.effective_user.id):
        return
    session = get_session(update.effective_user.id)
    if context.args:
        raw = context.args[0].strip()
        if raw.isdigit():
            uid = int(raw)
            name, uname = "Admin", ""
            try:
                chat = await context.bot.get_chat(uid)
                name = chat.full_name or "Admin"
                uname = chat.username or ""
            except Exception:
                pass
            ADMINS[uid] = {"name": name, "username": uname}
            await update.message.reply_text(f"✅ <b>Admin added:</b> <code>{uid}</code>", parse_mode="HTML")
            return
    session.mode = "wait_add_admin_id"
    await update.message.reply_text("➕ <b>New admin ka numeric ID bhejein:</b>", parse_mode="HTML")


async def cmd_removeadmin(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_owner(update.effective_user.id):
        return
    entries = list(ADMINS.items())
    lines = ["🗑️ <b>Admin List (Remove karne ke liye serial number bhejein):</b>\n"]
    for idx, (uid, info) in enumerate(entries, start=1):
        role = "Owner" if uid == OWNER_ID else "Admin"
        uname = f"@{info['username']}" if info.get("username") else "N/A"
        lines.append(f"{idx}. <b>{info.get('name', 'User')}</b> ({uname}) — <code>{uid}</code> [{role}]")
    session = get_session(update.effective_user.id)
    session.mode = "wait_remove_admin_serial"
    await update.message.reply_text("\n".join(lines), parse_mode="HTML")


async def on_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if not is_authorized(query.from_user.id):
        await query.answer()
        return
    await query.answer()
    session = get_session(query.from_user.id)
    data = query.data

    try:
        await query.edit_message_reply_markup(reply_markup=None)
    except Exception:
        pass

    if data == "show_admins":
        boxes = format_admins_boxes()
        await query.message.reply_text(
            "👥 <b>Admins List</b>\n\n" + "\n\n".join(boxes),
            parse_mode="HTML",
        )
    elif data == "clear_all":
        session.cleanup()
        await query.message.reply_text("🧹 <b>Temp files cleared.</b>", parse_mode="HTML", reply_markup=start_keyboard())
    elif data == "mode_photo_pdf":
        session.cleanup()
        session.mode = "photo_batch"
        session.ensure_dir()
        await query.message.reply_text("📸 <b>Photo bhejein</b> <i>(A4 Full-HD batch shuru)</i>.", parse_mode="HTML")
    elif data == "mode_pdf_img":
        session.cleanup()
        session.mode = "pdf_to_img_wait_file"
        session.ensure_dir()
        await query.message.reply_text("📄 <b>PDF file bhejein</b>.", parse_mode="HTML")
    elif data == "mode_vid_mp3":
        session.cleanup()
        session.mode = "wait_video_mp3"
        session.ensure_dir()
        await query.message.reply_text("🎵 <b>Video bhejein</b> <i>(High-Quality MP3 milega)</i>.", parse_mode="HTML")
    elif data == "mode_lock_only":
        session.cleanup()
        session.mode = "lock_only_wait_file"
        session.ensure_dir()
        await query.message.reply_text("🔒 <b>PDF file bhejein</b>.", parse_mode="HTML")
    elif data == "mode_img_conv":
        session.cleanup()
        session.mode = "wait_img_fmt"
        session.ensure_dir()
        await query.message.reply_text("🔄 <b>Format chunein:</b>", parse_mode="HTML", reply_markup=img_format_keyboard())
    elif data.startswith("fmt_"):
        session.img_format = data.split("_", 1)[1]
        session.mode = "wait_img_fmt_file"
        await query.message.reply_text(f"✨ Format: <b>{session.img_format}</b>. <i>Photo bhejein.</i>", parse_mode="HTML")
    elif data == "batch_add":
        session.mode = "photo_batch"
        await query.message.reply_text(f"➕ Agla photo bhejein <i>(Current: {len(session.photos)})</i>.", parse_mode="HTML")
    elif data == "batch_done":
        if not session.photos:
            await query.message.reply_text("<i>Koi photo nahi mila.</i>", parse_mode="HTML")
            return
        session.mode = "wait_photo_size"
        await query.message.reply_text(
            "📏 <b>Target size daalein</b> <i>(e.g. <code>60kb</code>, <code>2mb</code>, <code>12mb</code>, ya <code>Skip</code>)</i>:",
            parse_mode="HTML",
        )
    elif data == "final_direct":
        await deliver_final_pdf(query.message, session, password=None)
    elif data == "final_lock":
        session.mode = "wait_photo_lock_pwd"
        await query.message.reply_text("🔐 <b>Password bhejein:</b>", parse_mode="HTML")


async def deliver_final_pdf(message, session: UserSession, password: Optional[str]) -> None:
    if session.busy or not session.photos:
        return
    session.busy = True
    session.task_name = "Photo -> A4 HD PDF"
    status_msg = await message.reply_text("⚡ <b>Building A4 Full-HD PDF...</b>", parse_mode="HTML")
    try:
        out_pdf = os.path.join(session.work_dir, "output_a4_hd.pdf")
        build_a4_hd_pdf(session.photos, out_pdf, session.target_bytes)
        send_path = out_pdf
        if password:
            locked_path = os.path.join(session.work_dir, "output_a4_hd_locked.pdf")
            send_path = lock_pdf(out_pdf, locked_path, password)
        size_kb = os.path.getsize(send_path) / 1024
        with open(send_path, "rb") as f:
            await message.reply_document(
                document=f,
                filename=os.path.basename(send_path),
                caption=f"✨ <b>A4 Full-HD PDF</b> • <i>{size_kb:.1f} KB</i>",
                parse_mode="HTML",
            )
        await status_msg.edit_text("✅ <b>Done! Auto-cleared.</b>", parse_mode="HTML")
    finally:
        session.cleanup()


async def send_pdf_pages_fast(message, session: UserSession, target_bytes: Optional[int]) -> None:
    session.busy = True
    session.paused = False
    session.cancelled = False
    session.task_name = "PDF -> HD Photos"
    doc = fitz.open(session.pdf_path)
    total = min(len(doc), MAX_PAGES_PER_JOB)
    mat = fitz.Matrix(300 / 72, 300 / 72)

    status_msg = await message.reply_text(
        f"⚡ <b>Live Processing: PDF to HD Photos</b>\n"
        f"Progress: <code>[{make_bar(0, total)}]</code> <b>0%</b>\n"
        f"📄 Page: <b>0/{total}</b> • 🎯 <i>300 DPI HD</i>",
        parse_mode="HTML",
    )

    t0 = time.monotonic()
    last_edit = t0
    sent_bytes = 0

    try:
        for idx in range(total):
            if not await wait_if_paused(session):
                await status_msg.edit_text("⏹️ <b>Stopped & cleaned.</b>", parse_mode="HTML")
                return

            pix = doc[idx].get_pixmap(matrix=mat, alpha=False)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            data = encode_image_bytes(img, "PNG", target_bytes)
            sent_bytes += len(data)

            bio = io.BytesIO(data)
            bio.name = f"page_{idx+1}_of_{total}.png"
            await message.reply_document(
                document=bio,
                filename=bio.name,
                caption=f"📄 <b>Page {idx+1}/{total}</b> • <i>{len(data)/1024:.1f} KB</i>",
                parse_mode="HTML",
            )

            now = time.monotonic()
            pct = int(((idx + 1) / total) * 100)
            elapsed = max(0.01, now - t0)
            speed_mb = (sent_bytes / (1024 * 1024)) / elapsed
            eta = int((elapsed / (idx + 1)) * (total - (idx + 1)))
            session.progress_text = f"{pct}% ({idx+1}/{total}) • {speed_mb:.2f} MB/s • ETA {eta}s"

            if (now - last_edit >= 1.2) or (idx + 1 == total):
                try:
                    await status_msg.edit_text(
                        f"⚡ <b>Live Processing: PDF to HD Photos</b>\n"
                        f"Progress: <code>[{make_bar(idx+1, total)}]</code> <b>{pct}%</b>\n"
                        f"📄 Page: <b>{idx+1}/{total}</b> • 🎯 <i>300 DPI HD</i>\n"
                        f"🚀 Speed: <b>{speed_mb:.2f} MB/s</b> • ⏱️ ETA: <b>{eta}s</b>\n"
                        f"🛡️ <i>Zero-Storage: Auto-Delete Active</i>",
                        parse_mode="HTML",
                    )
                except Exception:
                    pass
                last_edit = now

            await asyncio.sleep(0.02)

        try:
            await status_msg.edit_text(
                f"✅ <b>Sabhi {total} Pages Full-HD PNG bhej diye gaye!</b>\n"
                f"🧹 <i>Zero-Storage: Auto-cleared.</i>",
                parse_mode="HTML",
            )
        except Exception:
            pass
    finally:
        doc.close()
        session.cleanup()


async def on_video(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update.effective_user.id):
        return
    session = get_session(update.effective_user.id)
    if session.busy:
        return
    session.busy = True
    session.paused = False
    session.cancelled = False
    session.task_name = "Video -> MP3"
    session.progress_text = "Downloading video..."
    work_dir = session.ensure_dir()
    status_msg = await update.message.reply_text("🎵 <b>Extracting High-Quality MP3...</b>", parse_mode="HTML")

    try:
        video = update.message.video or update.message.document
        tg_file = await video.get_file()
        in_vid = os.path.join(work_dir, "input_video.mp4")
        out_mp3 = os.path.join(work_dir, "output_hq.mp3")
        await tg_file.download_to_drive(in_vid)

        if not await wait_if_paused(session):
            await status_msg.edit_text("⏹️ <b>Stopped & cleaned.</b>", parse_mode="HTML")
            return

        ffmpeg_exe, _, _ = static_ffmpeg.run.get_or_fetch_platform_executables_else_raise()
        proc = await asyncio.create_subprocess_exec(
            ffmpeg_exe,
            "-y",
            "-i",
            in_vid,
            "-vn",
            "-acodec",
            "libmp3lame",
            "-b:a",
            "320k",
            out_mp3,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await proc.wait()

        if session.cancelled or not os.path.exists(out_mp3):
            await status_msg.edit_text("⏹️ <b>Cancelled / failed & cleaned.</b>", parse_mode="HTML")
            return

        size_mb = os.path.getsize(out_mp3) / (1024 * 1024)
        with open(out_mp3, "rb") as f:
            await update.message.reply_audio(
                audio=f,
                filename="output_hq.mp3",
                caption=f"🎵 <b>High-Quality MP3 (320kbps)</b> • <i>{size_mb:.2f} MB</i>",
                parse_mode="HTML",
            )
        await status_msg.edit_text("✅ <b>MP3 sent! Auto-cleared.</b>", parse_mode="HTML")
    finally:
        session.cleanup()


async def on_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update.effective_user.id):
        return
    session = get_session(update.effective_user.id)
    if session.busy:
        return
    work_dir = session.ensure_dir()
    photo = update.message.photo[-1]
    tg_file = await photo.get_file()
    local_path = os.path.join(work_dir, f"img_{len(session.photos)+1}_{uuid.uuid4().hex[:6]}.jpg")
    await tg_file.download_to_drive(local_path)

    if session.mode == "wait_img_fmt_file":
        session.photos = [local_path]
        session.mode = "wait_photo_size_img"
        await update.message.reply_text("📏 <b>Target size daalein</b> <i>(e.g. 60kb, 2mb, 12mb, ya Skip)</i>:", parse_mode="HTML")
        return

    session.mode = "photo_batch"
    session.photos.append(local_path)
    await update.message.reply_text(
        f"✅ <b>Page {len(session.photos)} added.</b>",
        parse_mode="HTML",
        reply_markup=batch_keyboard(len(session.photos)),
    )


async def on_document(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update.effective_user.id):
        return
    session = get_session(update.effective_user.id)
    doc = update.message.document
    name_low = (doc.file_name or "").lower()

    if session.mode == "wait_video_mp3" and name_low.endswith((".mp4", ".mkv", ".mov", ".webm", ".avi")):
        await on_video(update, context)
        return

    if not name_low.endswith(".pdf"):
        return

    prev_mode = session.mode
    session.cleanup()
    work_dir = session.ensure_dir()
    pdf_path = os.path.join(work_dir, "input.pdf")
    tg_file = await doc.get_file()
    await tg_file.download_to_drive(pdf_path)
    session.pdf_path = pdf_path

    if prev_mode == "lock_only_wait_file":
        session.mode = "lock_only_wait_pwd"
        await update.message.reply_text("🔒 <b>Password bhejein:</b>", parse_mode="HTML")
        return

    try:
        with pikepdf.open(pdf_path):
            session.mode = "wait_pdf_img_size"
            await update.message.reply_text(
                "📏 <b>Har page ke HD photo ka target size daalein</b> <i>(e.g. 60kb, 2mb, ya Skip)</i>:",
                parse_mode="HTML",
            )
    except pikepdf.PasswordError:
        session.mode = "pdf_wait_pwd"
        await update.message.reply_text("🔐 <b>Password-protected PDF. Password daalein:</b>", parse_mode="HTML")


async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update.effective_user.id):
        return
    session = get_session(update.effective_user.id)
    text = (update.message.text or "").strip()

    if session.mode == "wait_add_admin_id" and is_owner(update.effective_user.id):
        session.mode = "idle"
        if not text.isdigit():
            await update.message.reply_text("❌ <b>Valid numeric ID bhejein.</b>", parse_mode="HTML")
            return
        uid = int(text)
        name, uname = "Admin", ""
        try:
            chat = await context.bot.get_chat(uid)
            name = chat.full_name or "Admin"
            uname = chat.username or ""
        except Exception:
            pass
        ADMINS[uid] = {"name": name, "username": uname}
        await update.message.reply_text(f"✅ <b>Admin added:</b> <code>{uid}</code>", parse_mode="HTML")
        return

    if session.mode == "wait_remove_admin_serial" and is_owner(update.effective_user.id):
        session.mode = "idle"
        entries = list(ADMINS.items())
        if not text.isdigit() or not (1 <= int(text) <= len(entries)):
            await update.message.reply_text("❌ <b>Valid serial number bhejein.</b>", parse_mode="HTML")
            return
        uid, _ = entries[int(text) - 1]
        if uid == OWNER_ID:
            await update.message.reply_text("⚠️ <b>Owner remove nahi ho sakta.</b>", parse_mode="HTML")
            return
        ADMINS.pop(uid, None)
        await update.message.reply_text(f"🗑️ <b>Admin removed:</b> <code>{uid}</code>", parse_mode="HTML")
        return

    if session.mode == "wait_photo_size":
        parsed = parse_size_to_bytes(text)
        if parsed == -1:
            await update.message.reply_text("<i>Valid size daalein (e.g. 60kb, 2mb, 12mb, ya Skip).</i>", parse_mode="HTML")
            return
        session.target_bytes = parsed
        session.mode = "wait_photo_lock_pwd"
        await update.message.reply_text("🔐 <b>Final step:</b>", parse_mode="HTML", reply_markup=lock_choice_keyboard())

    elif session.mode == "wait_photo_size_img":
        parsed = parse_size_to_bytes(text)
        if parsed == -1:
            await update.message.reply_text("<i>Valid size daalein (e.g. 60kb, 2mb, 12mb, ya Skip).</i>", parse_mode="HTML")
            return
        session.busy = True
        try:
            out_img = os.path.join(session.work_dir, f"converted.{session.img_format.lower()}")
            adjust_image_file(session.photos[0], out_img, session.img_format, parsed)
            with open(out_img, "rb") as f:
                await update.message.reply_document(
                    document=f,
                    filename=os.path.basename(out_img),
                    caption=f"✨ <b>{session.img_format}</b> • <i>{os.path.getsize(out_img)/1024:.1f} KB</i>",
                    parse_mode="HTML",
                )
        finally:
            session.cleanup()

    elif session.mode == "wait_photo_lock_pwd":
        await deliver_final_pdf(update.message, session, password=text)

    elif session.mode == "lock_only_wait_pwd":
        session.busy = True
        try:
            out_pdf = os.path.join(session.work_dir, "locked.pdf")
            lock_pdf(session.pdf_path, out_pdf, text)
            with open(out_pdf, "rb") as f:
                await update.message.reply_document(document=f, filename="locked.pdf", caption="🔒 <b>PDF Locked!</b>", parse_mode="HTML")
        finally:
            session.cleanup()

    elif session.mode == "pdf_wait_pwd":
        unlocked_path = os.path.join(session.work_dir, "unlocked.pdf")
        try:
            unlock_pdf(session.pdf_path, unlocked_path, text)
            session.pdf_path = unlocked_path
            session.mode = "wait_pdf_img_size"
            await update.message.reply_text(
                "🔓 <b>Unlocked!</b> <i>Target size daalein (e.g. 60kb, 2mb, ya Skip):</i>",
                parse_mode="HTML",
            )
        except pikepdf.PasswordError:
            await update.message.reply_text("❌ <b>Galat password. Dobara daalein:</b>", parse_mode="HTML")

    elif session.mode == "wait_pdf_img_size":
        parsed = parse_size_to_bytes(text)
        if parsed == -1:
            await update.message.reply_text("<i>Valid size daalein (e.g. 60kb, 2mb, ya Skip).</i>", parse_mode="HTML")
            return
        await send_pdf_pages_fast(update.message, session, parsed)


async def health_handler(request: web.Request) -> web.Response:
    return web.Response(text="OK")


async def run_all() -> None:
    if not BOT_TOKEN:
        raise RuntimeError("BOT_TOKEN missing")

    web_app = web.Application()
    web_app.router.add_get("/health", health_handler)
    runner = web.AppRunner(web_app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", PORT)
    await site.start()

    app = Application.builder().token(BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("pause", cmd_pause))
    app.add_handler(CommandHandler("resume", cmd_resume))
    app.add_handler(CommandHandler("stop", cmd_stop))
    app.add_handler(CommandHandler("addadmin", cmd_addadmin))
    app.add_handler(CommandHandler("removeadmin", cmd_removeadmin))
    app.add_handler(CallbackQueryHandler(on_callback))
    app.add_handler(MessageHandler(filters.PHOTO, on_photo))
    app.add_handler(MessageHandler(filters.VIDEO, on_video))
    app.add_handler(MessageHandler(filters.Document.ALL, on_document))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))

    await app.initialize()
    await app.start()
    await app.updater.start_polling(drop_pending_updates=True)

    try:
        while True:
            await asyncio.sleep(3600)
    finally:
        await app.updater.stop()
        await app.stop()
        await app.shutdown()
        await runner.cleanup()


if __name__ == "__main__":
    asyncio.run(run_all())
