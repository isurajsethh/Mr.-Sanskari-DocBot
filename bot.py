import asyncio
import gc
import io
import os
import re
import shutil
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import fitz  # PyMuPDF
import pikepdf
import static_ffmpeg
from aiohttp import web
from PIL import Image, ImageOps
from pyrogram import Client
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.error import RetryAfter, TimedOut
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
API_ID = int(os.environ.get("API_ID", "0"))
API_HASH = os.environ.get("API_HASH", "").strip()
PORT = int(os.environ.get("PORT", "10000"))

MAX_PAGES_PER_JOB = 120
MAX_TARGET_BYTES = 48 * 1024 * 1024
BOT_API_MAX_DOWNLOAD = 20 * 1024 * 1024
BOT_API_MAX_UPLOAD = 50 * 1024 * 1024
RENDER_WORKERS = 2

A4_RECT = fitz.paper_rect("a4")

ADMINS: Dict[int, Dict[str, str]] = {
    OWNER_ID: {"name": "Owner", "username": "isurajsethh"},
    5472053812: {"name": "Admin 1", "username": ""},
    7799724380: {"name": "Admin 2", "username": ""},
}

EXECUTOR = ThreadPoolExecutor(max_workers=RENDER_WORKERS)
MT_CLIENT: Optional[Client] = None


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
        kwargs = {"optimize": False}
        if pil_fmt in {"JPEG", "WEBP"}:
            kwargs["quality"] = 90
        im.save(buf, format=pil_fmt, **kwargs)
        return buf.getvalue()

    if pil_fmt in {"JPEG", "WEBP"}:
        lo, hi = 25, 92
        best: Optional[bytes] = None
        for _ in range(3):
            mid = (lo + hi) // 2
            buf = io.BytesIO()
            im.save(buf, format=pil_fmt, quality=mid, optimize=False)
            data = buf.getvalue()
            if len(data) <= target_bytes:
                best = data
                lo = mid + 1
            else:
                hi = mid - 1
        if best is None:
            buf = io.BytesIO()
            im.save(buf, format=pil_fmt, quality=50, optimize=False)
            best = buf.getvalue()
        return best

    buf = io.BytesIO()
    im.save(buf, format=pil_fmt, optimize=False)
    return buf.getvalue()


def render_single_page_sync(pdf_path: str, page_idx: int, dpi: int, target_bytes: Optional[int]) -> Tuple[int, bytes]:
    doc = fitz.open(pdf_path)
    try:
        page = doc[page_idx]
        mat = fitz.Matrix(dpi / 72, dpi / 72)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        fmt = "JPEG" if target_bytes is not None else "PNG"
        data = encode_image_bytes(img, fmt, target_bytes)
        del pix, img
        return page_idx, data
    finally:
        doc.close()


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
                pix = page.get_pixmap(dpi=160, alpha=False)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=75, optimize=False)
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


async def send_doc_with_retry(
    message,
    file_path: str,
    filename: str,
    caption: str,
    retries: int = 3,
) -> None:
    for attempt in range(1, retries + 1):
        try:
            with open(file_path, "rb") as f:
                await message.reply_document(
                    document=f,
                    filename=filename,
                    caption=caption,
                    parse_mode="HTML",
                    read_timeout=180,
                    write_timeout=180,
                    connect_timeout=60,
                    pool_timeout=60,
                )
            return
        except RetryAfter as e:
            await asyncio.sleep(float(e.retry_after) + 1.0)
        except TimedOut:
            if attempt == retries:
                raise
            await asyncio.sleep(2.0 * attempt)


async def send_audio_with_retry(
    message,
    file_path: str,
    filename: str,
    caption: str,
    retries: int = 3,
) -> None:
    for attempt in range(1, retries + 1):
        try:
            with open(file_path, "rb") as f:
                await message.reply_audio(
                    audio=f,
                    filename=filename,
                    caption=caption,
                    parse_mode="HTML",
                    read_timeout=180,
                    write_timeout=180,
                    connect_timeout=60,
                    pool_timeout=60,
                )
            return
        except RetryAfter as e:
            await asyncio.sleep(float(e.retry_after) + 1.0)
        except TimedOut:
            if attempt == retries:
                raise
            await asyncio.sleep(2.0 * attempt)


async def download_video_any_size(
    update: Update,
    file_size: int,
    in_vid: str,
) -> None:
    if 0 < file_size <= BOT_API_MAX_DOWNLOAD:
        media = update.message.video or update.message.document
        tg_file = await media.get_file()
        await tg_file.download_to_drive(in_vid)
        return

    if MT_CLIENT is None or not API_ID or not API_HASH:
        raise RuntimeError("20 MB se bade video ke liye API_ID aur API_HASH env vars zaroori hain.")
    msg = await MT_CLIENT.get_messages(update.effective_chat.id, update.message.message_id)
    downloaded = await MT_CLIENT.download_media(msg, file_name=in_vid)
    if not downloaded:
        raise RuntimeError("MTProto video download fail ho gaya.")


async def upload_mp3_any_size(
    update: Update,
    out_mp3: str,
    caption: str,
) -> None:
    mp3_size = os.path.getsize(out_mp3)
    if mp3_size <= BOT_API_MAX_UPLOAD:
        await send_audio_with_retry(update.message, out_mp3, "output_hq.mp3", caption)
        return

    if MT_CLIENT is None:
        raise RuntimeError("50 MB se bade MP3 ke liye MTProto client active hona chahiye.")
    clean_cap = caption.replace("<b>", "").replace("</b>", "").replace("<i>", "").replace("</i>", "")
    await MT_CLIENT.send_audio(
        chat_id=update.effective_chat.id,
        audio=out_mp3,
        file_name="output_hq.mp3",
        caption=clean_cap,
    )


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


async def format_admins_boxes(context: ContextTypes.DEFAULT_TYPE) -> List[str]:
    boxes: List[str] = []
    for idx, (uid, info) in enumerate(ADMINS.items(), start=1):
        name = info.get("name") or "User"
        uname = info.get("username") or ""
        if not uname or name.startswith("Admin "):
            try:
                chat = await context.bot.get_chat(uid)
                name = chat.full_name or name
                uname = chat.username or uname
                info["name"] = name
                info["username"] = uname
            except Exception:
                pass
        uname_fmt = f"@{uname}" if uname else "N/A"
        role = "Owner" if uid == OWNER_ID else "Admin"
        boxes.append(
            f"╭─────────────────╮\n"
            f"│ <b>Serial ID:</b> #{idx} ({role})\n"
            f"│ <b>Name:</b> {name}\n"
            f"│ <b>Username:</b> {uname_fmt}\n"
            f"│ <b>Numeric ID:</b> <code>{uid}</code>\n"
            f"╰─────────────────╯"
        )
    return boxes


async def wait_if_paused(session: UserSession) -> bool:
    while session.paused and not session.cancelled:
        await asyncio.sleep(0.3)
    return not session.cancelled


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_authorized(update.effective_user.id):
        return
    session = get_session(update.effective_user.id)
    if not session.busy:
        session.cleanup()
    await update.message.reply_text(
        "✨ <b>Mr. Sanskari DocBot</b>\n"
        "• <i>Photo → A4 Full-HD PDF</i> (no quality picker)\n"
        "• <i>PDF → HD Photos</i> (download/render first, then upload)\n"
        "• <i>Video → High-Quality MP3</i> (200MB+ MTProto ready)\n"
        "• <b>Zero-Storage:</b> <i>temp files deleted only after 100% completion</i>",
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
    await update.message.reply_text("⏹️ <b>Stopping after current step & cleaning temp files...</b>", parse_mode="HTML")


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
        boxes = await format_admins_boxes(context)
        await query.message.reply_text("👥 <b>Admins List</b>\n\n" + "\n\n".join(boxes), parse_mode="HTML")
    elif data == "clear_all":
        if session.busy:
            await query.message.reply_text("⏳ <b>Active job chal raha hai. Pehle /stop karein.</b>", parse_mode="HTML")
            return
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
    status_msg = await message.reply_text("📥 <b>Downloading & Building A4 Full-HD PDF...</b>", parse_mode="HTML")
    try:
        out_pdf = os.path.join(session.work_dir, "output_a4_hd.pdf")
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(EXECUTOR, build_a4_hd_pdf, session.photos, out_pdf, session.target_bytes)
        send_path = out_pdf
        if password:
            locked_path = os.path.join(session.work_dir, "output_a4_hd_locked.pdf")
            send_path = await loop.run_in_executor(EXECUTOR, lock_pdf, out_pdf, locked_path, password)

        await status_msg.edit_text("📤 <b>Uploading A4 Full-HD PDF...</b>", parse_mode="HTML")
        size_kb = os.path.getsize(send_path) / 1024
        await send_doc_with_retry(
            message,
            send_path,
            os.path.basename(send_path),
            f"✨ <b>A4 Full-HD PDF</b> • <i>{size_kb:.1f} KB</i>",
        )
        await status_msg.edit_text("✅ <b>100% Complete! Temp files deleted.</b>", parse_mode="HTML")
    except Exception as e:
        await status_msg.edit_text(f"❌ <b>Error:</b> <code>{e}</code>", parse_mode="HTML")
    finally:
        session.cleanup()


async def send_pdf_pages_fast(message, session: UserSession, target_bytes: Optional[int]) -> None:
    session.busy = True
    session.paused = False
    session.cancelled = False
    session.task_name = "PDF -> HD Photos"

    with fitz.open(session.pdf_path) as doc:
        total = min(len(doc), MAX_PAGES_PER_JOB)

    dpi = 180 if total > 20 else 220
    ext = "jpg" if target_bytes is not None else "png"
    out_dir = session.ensure_dir()

    status_msg = await message.reply_text(
        f"📥 <b>Downloading & Rendering HD Pages</b>\n"
        f"Progress: <code>[{make_bar(0, total)}]</code> <b>0%</b>\n"
        f"📄 Rendered: <b>0/{total}</b> • 🎯 <i>{dpi} DPI HD</i>",
        parse_mode="HTML",
    )

    loop = asyncio.get_running_loop()
    page_files: List[Optional[str]] = [None] * total
    t0 = time.monotonic()
    last_edit = t0

    try:
        for idx in range(total):
            if not await wait_if_paused(session):
                await status_msg.edit_text("⏹️ <b>Stopped & cleaned.</b>", parse_mode="HTML")
                return

            _, data = await loop.run_in_executor(
                EXECUTOR, render_single_page_sync, session.pdf_path, idx, dpi, target_bytes
            )
            p_path = os.path.join(out_dir, f"page_{idx+1}.{ext}")
            with open(p_path, "wb") as f:
                f.write(data)
            page_files[idx] = p_path
            del data

            done_count = idx + 1
            session.progress_text = f"Download/Render: {done_count}/{total}"
            now = time.monotonic()
            if (now - last_edit >= 1.2) or (done_count == total):
                pct = int((done_count / total) * 100)
                speed_p = done_count / max(0.01, now - t0)
                try:
                    await status_msg.edit_text(
                        f"📥 <b>Downloading & Rendering HD Pages</b>\n"
                        f"Progress: <code>[{make_bar(done_count, total)}]</code> <b>{pct}%</b>\n"
                        f"📄 Rendered: <b>{done_count}/{total}</b> • 🎯 <i>{dpi} DPI HD</i>\n"
                        f"⚡ Speed: <b>{speed_p:.1f} pages/s</b>",
                        parse_mode="HTML",
                    )
                except Exception:
                    pass
                last_edit = now

        uploaded = 0
        u_start = time.monotonic()
        u_last = u_start

        try:
            await status_msg.edit_text(
                f"📤 <b>Uploading HD Photos</b>\n"
                f"Progress: <code>[{make_bar(0, total)}]</code> <b>0%</b>\n"
                f"📄 Uploaded: <b>0/{total}</b>",
                parse_mode="HTML",
            )
        except Exception:
            pass

        for idx, p_path in enumerate(page_files, start=1):
            if not await wait_if_paused(session):
                await status_msg.edit_text("⏹️ <b>Stopped & cleaned.</b>", parse_mode="HTML")
                return
            if not p_path or not os.path.exists(p_path):
                continue

            size_kb = os.path.getsize(p_path) / 1024
            await send_doc_with_retry(
                message,
                p_path,
                f"page_{idx}_of_{total}.{ext}",
                f"📄 <b>Page {idx}/{total}</b> • <i>{size_kb:.1f} KB</i>",
            )
            uploaded = idx
            session.progress_text = f"Uploading: {uploaded}/{total}"

            now = time.monotonic()
            if (now - u_last >= 1.2) or (uploaded == total):
                pct = int((uploaded / total) * 100)
                eta = int(((now - u_start) / max(1, uploaded)) * (total - uploaded))
                try:
                    await status_msg.edit_text(
                        f"📤 <b>Uploading HD Photos</b>\n"
                        f"Progress: <code>[{make_bar(uploaded, total)}]</code> <b>{pct}%</b>\n"
                        f"📄 Uploaded: <b>{uploaded}/{total}</b> • ⏱️ ETA: <b>{eta}s</b>",
                        parse_mode="HTML",
                    )
                except Exception:
                    pass
                u_last = now

        await status_msg.edit_text(
            f"✅ <b>100% Complete! Sabhi {total} HD photos bhej diye gaye.</b>\n"
            f"🧹 <i>Zero-Storage: Temp files permanently deleted.</i>",
            parse_mode="HTML",
        )
    except Exception as e:
        await status_msg.edit_text(f"❌ <b>Error:</b> <code>{e}</code>", parse_mode="HTML")
    finally:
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
    work_dir = session.ensure_dir()

    status_msg = await update.message.reply_text("📥 <b>Downloading Video...</b>", parse_mode="HTML")
    try:
        media = update.message.video or update.message.document
        file_size = getattr(media, "file_size", 0) or 0
        in_vid = os.path.join(work_dir, "input_video.mp4")
        out_mp3 = os.path.join(work_dir, "output_hq.mp3")

        await download_video_any_size(update, file_size, in_vid)

        if not await wait_if_paused(session):
            await status_msg.edit_text("⏹️ <b>Stopped & cleaned.</b>", parse_mode="HTML")
            return

        await status_msg.edit_text("📤 <b>Converting & Uploading 320kbps MP3...</b>", parse_mode="HTML")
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
            await status_msg.edit_text("⏹️ <b>Cancelled & cleaned.</b>", parse_mode="HTML")
            return

        size_mb = os.path.getsize(out_mp3) / (1024 * 1024)
        caption = f"🎵 <b>High-Quality MP3 (320kbps)</b> • <i>{size_mb:.2f} MB</i>"
        await upload_mp3_any_size(update, out_mp3, caption)
        await status_msg.edit_text("✅ <b>100% Complete! Temp files deleted.</b>", parse_mode="HTML")
    except Exception as e:
        await status_msg.edit_text(f"❌ <b>Error:</b> <code>{e}</code>", parse_mode="HTML")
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
    if not session.busy:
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
        status_msg = await update.message.reply_text("📥 <b>Processing Image...</b>", parse_mode="HTML")
        try:
            out_img = os.path.join(session.work_dir, f"converted.{session.img_format.lower()}")
            adjust_image_file(session.photos[0], out_img, session.img_format, parsed)
            await status_msg.edit_text("📤 <b>Uploading Converted Image...</b>", parse_mode="HTML")
            await send_doc_with_retry(
                update.message,
                out_img,
                os.path.basename(out_img),
                f"✨ <b>{session.img_format}</b> • <i>{os.path.getsize(out_img)/1024:.1f} KB</i>",
            )
            await status_msg.edit_text("✅ <b>100% Complete! Temp files deleted.</b>", parse_mode="HTML")
        finally:
            session.cleanup()

    elif session.mode == "wait_photo_lock_pwd":
        await deliver_final_pdf(update.message, session, password=text)

    elif session.mode == "lock_only_wait_pwd":
        session.busy = True
        status_msg = await update.message.reply_text("📥 <b>Locking PDF...</b>", parse_mode="HTML")
        try:
            out_pdf = os.path.join(session.work_dir, "locked.pdf")
            lock_pdf(session.pdf_path, out_pdf, text)
            await status_msg.edit_text("📤 <b>Uploading Locked PDF...</b>", parse_mode="HTML")
            await send_doc_with_retry(update.message, out_pdf, "locked.pdf", "🔒 <b>PDF Locked!</b>")
            await status_msg.edit_text("✅ <b>100% Complete! Temp files deleted.</b>", parse_mode="HTML")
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

    global MT_CLIENT
    if API_ID and API_HASH:
        MT_CLIENT = Client(
            name=f"docbot_mt_{uuid.uuid4().hex[:6]}",
            api_id=API_ID,
            api_hash=API_HASH,
            bot_token=BOT_TOKEN,
            in_memory=True,
        )
        await MT_CLIENT.start()

    app = (
        Application.builder()
        .token(BOT_TOKEN)
        .read_timeout(180)
        .write_timeout(180)
        .connect_timeout(60)
        .pool_timeout(60)
        .build()
    )
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("pause", cmd_pause))
    app.add_handler(CommandHandler("resume", cmd_resume))
    app.add_handler(CommandHandler("stop", cmd_stop))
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
        if MT_CLIENT is not None:
            await MT_CLIENT.stop()
        await runner.cleanup()


if __name__ == "__main__":
    asyncio.run(run_all())
