import asyncio
import gc
import io
import os
import re
import shutil
import tempfile
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import fitz  # PyMuPDF
import pikepdf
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
MAX_PAGES_PER_JOB = 60
MAX_TARGET_BYTES = 48 * 1024 * 1024  # Safe under Telegram 50 MB Bot API upload cap

A4_RECT = fitz.paper_rect("a4")  # 595 x 842 pt


@dataclass
class UserSession:
    mode: str = "idle"  # idle | photo_batch | wait_photo_size | wait_photo_lock_pwd | pdf_wait_pwd | wait_pdf_img_size | wait_pdf_out_size | wait_pdf_lock_pwd | wait_img_fmt_size
    job_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    work_dir: str = ""
    photos: List[str] = field(default_factory=list)
    pdf_path: Optional[str] = None
    pdf_password: Optional[str] = None
    target_bytes: Optional[int] = None
    img_format: str = "PNG"
    busy: bool = False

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
        self.pdf_password = None
        self.target_bytes = None
        self.mode = "idle"
        self.busy = False
        gc.collect()


SESSIONS: Dict[int, UserSession] = {}


def get_session(user_id: int) -> UserSession:
    if user_id not in SESSIONS:
        SESSIONS[user_id] = UserSession()
    return SESSIONS[user_id]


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


def adjust_image_to_target(img_path: str, out_path: str, fmt: str, target_bytes: Optional[int]) -> str:
    fmt_upper = fmt.upper()
    if fmt_upper == "JPG":
        pil_fmt = "JPEG"
    elif fmt_upper in {"PNG", "JPEG", "WEBP", "BMP", "TIFF"}:
        pil_fmt = fmt_upper
    else:
        pil_fmt = "PNG"

    with Image.open(img_path) as im:
        im = ImageOps.exif_transpose(im)
        if pil_fmt == "JPEG" and im.mode in ("RGBA", "LA", "P"):
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1] if "A" in im.getbands() else None)
            im = bg
        elif pil_fmt == "PNG" and im.mode not in ("RGB", "RGBA", "L"):
            im = im.convert("RGBA")

        if target_bytes is None:
            save_kwargs = {"optimize": True}
            if pil_fmt in {"JPEG", "WEBP"}:
                save_kwargs["quality"] = 95
            im.save(out_path, format=pil_fmt, **save_kwargs)
            return out_path

        # Shrink via binary search on quality/scale for lossy formats
        if pil_fmt in {"JPEG", "WEBP"}:
            lo, hi = 15, 96
            best_bytes: Optional[bytes] = None
            for _ in range(7):
                mid = (lo + hi) // 2
                buf = io.BytesIO()
                im.save(buf, format=pil_fmt, quality=mid, optimize=True)
                data = buf.getvalue()
                if len(data) <= target_bytes:
                    best_bytes = data
                    lo = mid + 1
                else:
                    hi = mid - 1

            # If still larger than target, downscale resolution slightly
            scale = 0.9
            cur = im
            while best_bytes is None and scale >= 0.35:
                w, h = max(1, int(im.width * scale)), max(1, int(im.height * scale))
                cur = im.resize((w, h), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                cur.save(buf, format=pil_fmt, quality=75, optimize=True)
                if len(buf.getvalue()) <= target_bytes:
                    best_bytes = buf.getvalue()
                    break
                scale -= 0.1

            if best_bytes is None:
                buf = io.BytesIO()
                cur.save(buf, format=pil_fmt, quality=40, optimize=True)
                best_bytes = buf.getvalue()

            # Controlled safe padding if user asked slightly larger than current file
            if len(best_bytes) < target_bytes and (target_bytes - len(best_bytes)) <= 2 * 1024 * 1024:
                best_bytes = best_bytes + (b"\x00" * (target_bytes - len(best_bytes)))

            with open(out_path, "wb") as f:
                f.write(best_bytes)
            return out_path

        # PNG / other formats: save HD first, apply controlled padding only if requested slightly larger
        buf = io.BytesIO()
        im.save(buf, format=pil_fmt, optimize=True)
        data = buf.getvalue()
        if target_bytes > len(data) and (target_bytes - len(data)) <= 2 * 1024 * 1024:
            data = data + (b"\x00" * (target_bytes - len(data)))
        with open(out_path, "wb") as f:
            f.write(data)
        return out_path


def build_a4_hd_pdf(photo_paths: List[str], out_pdf: str, target_bytes: Optional[int]) -> str:
    doc = fitz.open()
    for p in photo_paths[:MAX_PAGES_PER_JOB]:
        page = doc.new_page(width=A4_RECT.width, height=A4_RECT.height)
        # Full-bleed A4 (0 margin)
        page.insert_image(A4_RECT, filename=p, keep_proportion=False)

    doc.save(out_pdf, garbage=4, deflate=True)
    doc.close()

    if target_bytes is not None:
        cur_size = os.path.getsize(out_pdf)
        if cur_size > target_bytes:
            # Re-render pages at lower JPEG quality inside A4 to shrink
            src = fitz.open(out_pdf)
            dst = fitz.open()
            quality = 75
            for page in src:
                pix = page.get_pixmap(dpi=180, alpha=False)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=quality, optimize=True)
                np = dst.new_page(width=A4_RECT.width, height=A4_RECT.height)
                np.insert_image(A4_RECT, stream=buf.getvalue(), keep_proportion=False)
            tmp_shrink = out_pdf + ".shrink.pdf"
            dst.save(tmp_shrink, garbage=4, deflate=True)
            dst.close()
            src.close()
            os.replace(tmp_shrink, out_pdf)
        elif cur_size < target_bytes and (target_bytes - cur_size) <= 15 * 1024 * 1024:
            # Non-destructive trailing comment padding for approximate target size
            with open(out_pdf, "ab") as f:
                f.write(b"\n% " + (b"0" * (target_bytes - cur_size - 3)))
    return out_pdf


def lock_pdf(in_pdf: str, out_pdf: str, password: str) -> str:
    with pikepdf.open(in_pdf) as pdf:
        pdf.save(
            out_pdf,
            encryption=pikepdf.Encryption(user=password, owner=password, R=6),
        )
    return out_pdf


def unlock_pdf(in_pdf: str, out_pdf: str, password: Optional[str]) -> str:
    kwargs = {"password": password} if password else {}
    with pikepdf.open(in_pdf, **kwargs) as pdf:
        pdf.save(out_pdf)
    return out_pdf


def render_pdf_hd_pages(pdf_path: str, out_dir: str, fmt: str, target_bytes: Optional[int]) -> List[str]:
    doc = fitz.open(pdf_path)
    paths: List[str] = []
    zoom = 300 / 72  # Always Full HD 300 DPI
    mat = fitz.Matrix(zoom, zoom)
    ext = "jpg" if fmt.upper() in {"JPG", "JPEG"} else fmt.lower()
    for idx, page in enumerate(doc, start=1):
        if idx > MAX_PAGES_PER_JOB:
            break
        pix = page.get_pixmap(matrix=mat, alpha=False)
        raw_path = os.path.join(out_dir, f"raw_p{idx}.png")
        pix.save(raw_path)
        final_path = os.path.join(out_dir, f"page_{idx}.{ext}")
        adjust_image_to_target(raw_path, final_path, fmt, target_bytes)
        paths.append(final_path)
    doc.close()
    return paths


def start_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("Photo -> A4 HD PDF", callback_data="mode_photo_pdf"),
                InlineKeyboardButton("PDF -> HD Photos", callback_data="mode_pdf_img"),
            ],
            [
                InlineKeyboardButton("Image Convert + Size", callback_data="mode_img_conv"),
                InlineKeyboardButton("Clear Temp", callback_data="clear_all"),
            ],
        ]
    )


def batch_keyboard(count: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(f"Aur Page Jode ({count})", callback_data="batch_add"),
                InlineKeyboardButton("Direct PDF Banaye", callback_data="batch_done"),
            ]
        ]
    )


def lock_choice_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("PDF Lock Kare", callback_data="final_lock"),
                InlineKeyboardButton("Direct PDF", callback_data="final_direct"),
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


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    if OWNER_ID and user.id != OWNER_ID:
        return
    session = get_session(user.id)
    session.cleanup()
    await update.message.reply_text(
        "<b>Mr. Sanskari DocBot</b>\n"
        "• Photo → A4 Full-HD PDF (no quality picker)\n"
        "• PDF → HD Photos (auto password prompt if locked)\n"
        "• Manual Size (KB/MB) + Final Lock / Direct PDF\n"
        "• Zero-Storage: temp files auto-deleted after every job",
        parse_mode="HTML",
        reply_markup=start_keyboard(),
    )


async def on_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    user = query.from_user
    if OWNER_ID and user.id != OWNER_ID:
        await query.answer()
        return
    await query.answer()
    session = get_session(user.id)
    data = query.data

    # Auto-remove buttons on click to prevent double-clicks
    try:
        await query.edit_message_reply_markup(reply_markup=None)
    except Exception:
        pass

    if data == "clear_all":
        session.cleanup()
        await query.message.reply_text("Temp files cleared.", reply_markup=start_keyboard())
    elif data == "mode_photo_pdf":
        session.cleanup()
        session.mode = "photo_batch"
        session.ensure_dir()
        await query.message.reply_text("Photo bhejein (A4 HD batch shuru).")
    elif data == "mode_pdf_img":
        session.cleanup()
        session.mode = "pdf_wait_pwd"
        session.ensure_dir()
        await query.message.reply_text("PDF file bhejein.")
    elif data == "mode_img_conv":
        session.cleanup()
        session.mode = "wait_img_fmt_size"
        session.ensure_dir()
        await query.message.reply_text("Format chunein:", reply_markup=img_format_keyboard())
    elif data.startswith("fmt_"):
        session.img_format = data.split("_", 1)[1]
        await query.message.reply_text(
            f"Format: <b>{session.img_format}</b>. Ab photo bhejein.",
            parse_mode="HTML",
        )
    elif data == "batch_add":
        session.mode = "photo_batch"
        await query.message.reply_text(f"Agla photo bhejein (Current: {len(session.photos)}).")
    elif data == "batch_done":
        if not session.photos:
            await query.message.reply_text("Koi photo nahi mila. Pehle photo bhejein.")
            return
        session.mode = "wait_photo_size"
        await query.message.reply_text(
            "Target size daalein (jaise <code>60kb</code>, <code>2mb</code>, <code>12mb</code>, ya <code>Skip</code>):",
            parse_mode="HTML",
        )
    elif data == "final_direct":
        await deliver_final_pdf(query.message, session, password=None)
    elif data == "final_lock":
        session.mode = "wait_photo_lock_pwd"
        await query.message.reply_text("PDF lock karne ke liye password bhejein:")


async def deliver_final_pdf(message, session: UserSession, password: Optional[str]) -> None:
    if session.busy or not session.photos:
        return
    session.busy = True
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
                caption=f"A4 HD PDF ({size_kb:.1f} KB)",
            )
    finally:
        session.cleanup()


async def on_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    if OWNER_ID and user.id != OWNER_ID:
        return
    session = get_session(user.id)
    if session.busy:
        return
    work_dir = session.ensure_dir()
    photo = update.message.photo[-1]
    tg_file = await photo.get_file()
    local_path = os.path.join(work_dir, f"img_{len(session.photos)+1}_{uuid.uuid4().hex[:6]}.jpg")
    await tg_file.download_to_drive(local_path)

    if session.mode == "wait_img_fmt_size":
        session.photos = [local_path]
        session.mode = "wait_photo_size"
        await update.message.reply_text(
            "Target size daalein (jaise <code>60kb</code>, <code>500kb</code>, <code>12mb</code>, ya <code>Skip</code>):",
            parse_mode="HTML",
        )
        return

    session.mode = "photo_batch"
    session.photos.append(local_path)
    await update.message.reply_text(
        f"Page {len(session.photos)} added.",
        reply_markup=batch_keyboard(len(session.photos)),
    )


async def on_document(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    if OWNER_ID and user.id != OWNER_ID:
        return
    session = get_session(user.id)
    doc = update.message.document
    if not doc.file_name.lower().endswith(".pdf"):
        return

    session.cleanup()
    work_dir = session.ensure_dir()
    pdf_path = os.path.join(work_dir, "input.pdf")
    tg_file = await doc.get_file()
    await tg_file.download_to_drive(pdf_path)
    session.pdf_path = pdf_path

    # Check if encrypted
    try:
        with pikepdf.open(pdf_path):
            session.mode = "wait_pdf_img_size"
            await update.message.reply_text(
                "Har page ke HD photo ka target size daalein (jaise <code>60kb</code>, <code>2mb</code>, ya <code>Skip</code>):",
                parse_mode="HTML",
            )
    except pikepdf.PasswordError:
        session.mode = "pdf_wait_pwd"
        await update.message.reply_text("Yeh PDF password-protected hai. Password daalein:")


async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    if OWNER_ID and user.id != OWNER_ID:
        return
    session = get_session(user.id)
    text = (update.message.text or "").strip()

    if session.mode == "wait_photo_size":
        parsed = parse_size_to_bytes(text)
        if parsed == -1:
            await update.message.reply_text("Valid size daalein (e.g. 60kb, 2mb, 12mb, ya Skip).")
            return
        session.target_bytes = parsed
        if len(session.photos) == 1 and session.img_format != "PNG":
            session.busy = True
            try:
                out_img = os.path.join(session.work_dir, f"converted.{session.img_format.lower()}")
                adjust_image_to_target(session.photos[0], out_img, session.img_format, session.target_bytes)
                with open(out_img, "rb") as f:
                    await update.message.reply_document(document=f, filename=os.path.basename(out_img))
            finally:
                session.cleanup()
            return

        session.mode = "wait_photo_lock_pwd"
        await update.message.reply_text("Final step:", reply_markup=lock_choice_keyboard())

    elif session.mode == "wait_photo_lock_pwd":
        await deliver_final_pdf(update.message, session, password=text)

    elif session.mode == "pdf_wait_pwd":
        unlocked_path = os.path.join(session.work_dir, "unlocked.pdf")
        try:
            unlock_pdf(session.pdf_path, unlocked_path, text)
            session.pdf_path = unlocked_path
            session.mode = "wait_pdf_img_size"
            await update.message.reply_text(
                "PDF unlocked! Har page ke HD photo ka target size daalein (jaise <code>60kb</code>, <code>2mb</code>, ya <code>Skip</code>):",
                parse_mode="HTML",
            )
        except pikepdf.PasswordError:
            await update.message.reply_text("Galat password. Dobara password daalein:")

    elif session.mode == "wait_pdf_img_size":
        parsed = parse_size_to_bytes(text)
        if parsed == -1:
            await update.message.reply_text("Valid size daalein (e.g. 60kb, 2mb, ya Skip).")
            return
        session.busy = True
        try:
            img_paths = render_pdf_hd_pages(session.pdf_path, session.work_dir, "PNG", parsed)
            total = len(img_paths)
            for idx, p in enumerate(img_paths, start=1):
                with open(p, "rb") as f:
                    await update.message.reply_document(
                        document=f,
                        filename=f"page_{idx}_of_{total}.png",
                        caption=f"Page {idx}/{total} (HD)",
                    )
                await asyncio.sleep(0.25)
        finally:
            session.cleanup()


async def health_handler(request: web.Request) -> web.Response:
    return web.Response(text="OK")


async def run_all() -> None:
    if not BOT_TOKEN:
        raise RuntimeError("BOT_TOKEN missing")

    # Single HTTP server binding Render's $PORT for UptimeRobot /health checks
    web_app = web.Application()
    web_app.router.add_get("/health", health_handler)
    runner = web.AppRunner(web_app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", PORT)
    await site.start()

    app = Application.builder().token(BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CallbackQueryHandler(on_callback))
    app.add_handler(MessageHandler(filters.PHOTO, on_photo))
    app.add_handler(MessageHandler(filters.Document.PDF, on_document))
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