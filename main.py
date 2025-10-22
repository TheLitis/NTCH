"""Telegram moderation bot entry point."""
from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from collections import defaultdict, deque
from typing import Deque, Dict, Optional, Set

from telegram import Chat, ChatMember, Update, User
from telegram.constants import ChatMemberStatus
from telegram.error import TelegramError
from telegram.ext import (
    AIORateLimiter,
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

import model_utils
import storage

BOT_VERSION = "1.0.0"
MESSAGE_CACHE_TTL = 60.0
MODERATION_COOLDOWN_SECONDS = 2.0

LOGGER = logging.getLogger(__name__)

_message_cache: Dict[int, Deque[tuple[int, float]]] = defaultdict(deque)
_message_ids: Dict[int, Set[int]] = defaultdict(set)
_message_cache_lock = asyncio.Lock()

_rate_limit_state: Dict[int, float] = {}
_rate_limit_lock = asyncio.Lock()

MODEL_PATH: Optional[str] = None
VECTORIZER_PATH: Optional[str] = None
LABEL_ENCODER_PATH: Optional[str] = None


async def enforce_rate_limit(chat_id: int) -> None:
    """Ensure moderation responses are spaced out per chat."""
    while True:
        async with _rate_limit_lock:
            now = time.monotonic()
            last_action = _rate_limit_state.get(chat_id, 0.0)
            delta = now - last_action
            if delta >= MODERATION_COOLDOWN_SECONDS:
                _rate_limit_state[chat_id] = now
                return
            wait_time = MODERATION_COOLDOWN_SECONDS - delta
        await asyncio.sleep(wait_time)


async def is_admin(chat: Chat, user_id: int, context: ContextTypes.DEFAULT_TYPE) -> bool:
    try:
        member: ChatMember = await chat.get_member(user_id)
    except TelegramError as exc:
        LOGGER.warning("Failed to fetch member info: chat_id=%s user_id=%s error=%s", chat.id, user_id, exc)
        return False
    return member.status in {ChatMemberStatus.ADMINISTRATOR, ChatMemberStatus.OWNER}


async def cache_message(chat_id: int, message_id: int) -> bool:
    """Return True if the message was already processed within TTL."""
    now = time.time()
    async with _message_cache_lock:
        ids = _message_ids[chat_id]
        dq = _message_cache[chat_id]
        while dq and now - dq[0][1] > MESSAGE_CACHE_TTL:
            old_id, _ = dq.popleft()
            ids.discard(old_id)
        if message_id in ids:
            return True
        dq.append((message_id, now))
        ids.add(message_id)
    return False


async def resolve_target_user(update: Update, context: ContextTypes.DEFAULT_TYPE) -> Optional[User]:
    message = update.effective_message
    if message is None:
        return None
    if message.reply_to_message and message.reply_to_message.from_user:
        return message.reply_to_message.from_user

    if context.args:
        token = context.args[0]
        if token.isdigit():
            user_id = int(token)
            try:
                member = await context.bot.get_chat_member(message.chat_id, user_id)
                return member.user
            except TelegramError as exc:
                LOGGER.warning("Unable to resolve user by id: chat_id=%s user_id=%s error=%s", message.chat_id, user_id, exc)
                return None
        if token.startswith("@"):
            username = token
        else:
            username = f"@{token}"
        try:
            chat_obj = await context.bot.get_chat(username)
            user_id = chat_obj.id
            member = await context.bot.get_chat_member(message.chat_id, user_id)
            return member.user
        except TelegramError as exc:
            LOGGER.warning("Unable to resolve user by username: chat_id=%s username=%s error=%s", message.chat_id, username, exc)
            return None
    return None


def format_username(user: User) -> str:
    if user.username:
        return f"@{user.username}"
    if user.full_name:
        return user.full_name
    return str(user.id)


async def handle_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    if not message:
        return
    text = (
        "Привет! Я модератор бота. Сообщения классифицируются на агрессивные/неагрессивные. "
        "После трёх предупреждений в этом чате пользователь будет удалён."
    )
    await message.reply_text(text)


async def handle_warns(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    user = update.effective_user
    chat = update.effective_chat
    if not (message and user and chat):
        return

    target_user = None
    if context.args:
        if not await is_admin(chat, user.id, context):
            await message.reply_text("Команда с аргументами доступна только администраторам.")
            return
        target_user = await resolve_target_user(update, context)
        if target_user is None:
            await message.reply_text("Не удалось определить пользователя. Ответьте на его сообщение или укажите корректный @username.")
            return
    else:
        target_user = user

    count = await asyncio.to_thread(storage.get_warn_count, chat.id, target_user.id)
    await message.reply_text(
        f"{format_username(target_user)}, у вас {count} предупреждений в этом чате.",
        quote=False,
    )


async def handle_reset_warns(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    user = update.effective_user
    chat = update.effective_chat
    if not (message and user and chat):
        return

    if not await is_admin(chat, user.id, context):
        await message.reply_text("Только администраторы могут сбрасывать предупреждения.")
        return

    target_user = await resolve_target_user(update, context)
    if not target_user:
        await message.reply_text("Укажите пользователя через @username или ответьте на его сообщение.")
        return

    await asyncio.to_thread(storage.reset_warn, chat.id, target_user.id)
    await message.reply_text(
        f"Предупреждения для {format_username(target_user)} обнулены.",
        quote=False,
    )


async def handle_set_threshold(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    user = update.effective_user
    chat = update.effective_chat
    if not (message and user and chat):
        return

    if not await is_admin(chat, user.id, context):
        await message.reply_text("Только администраторы могут менять лимит предупреждений.")
        return

    if not context.args:
        await message.reply_text("Использование: /setthreshold N")
        return

    try:
        limit = int(context.args[0])
    except ValueError:
        await message.reply_text("Лимит должен быть целым числом.")
        return

    if limit < 1:
        await message.reply_text("Лимит должен быть положительным числом.")
        return

    await asyncio.to_thread(storage.set_warn_limit, chat.id, limit)
    await message.reply_text(f"Новый лимит предупреждений: {limit}.")


async def handle_status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    user = update.effective_user
    chat = update.effective_chat
    if not (message and user and chat):
        return

    if not await is_admin(chat, user.id, context):
        await message.reply_text("Только администраторы могут просматривать статус.")
        return

    limit = await asyncio.to_thread(storage.get_warn_limit, chat.id)
    warn_records = await asyncio.to_thread(storage.count_warn_records, chat.id)
    vectorizer = model_utils.get_vectorizer()
    vocabulary_size = len(getattr(vectorizer, "vocabulary_", {}))

    status_message = (
        f"Bot v{BOT_VERSION}\n"
        f"Chat ID: {chat.id}\n"
        f"Warn limit: {limit}\n"
        f"Warn records in chat: {warn_records}\n"
        f"Model path: {MODEL_PATH or 'n/a'}\n"
        f"Vectorizer path: {VECTORIZER_PATH or 'n/a'}\n"
        f"Label encoder path: {LABEL_ENCODER_PATH or 'n/a'}\n"
        f"TF-IDF vocabulary size: {vocabulary_size}"
    )
    await message.reply_text(status_message)


async def _schedule_unban(chat_id: int, user_id: int, context: ContextTypes.DEFAULT_TYPE) -> None:
    await asyncio.sleep(60)
    try:
        await context.bot.unban_chat_member(chat_id, user_id)
        LOGGER.debug("User unbanned after cooldown: chat_id=%s user_id=%s", chat_id, user_id)
    except TelegramError as exc:
        LOGGER.debug("Failed to unban user after cooldown: chat_id=%s user_id=%s error=%s", chat_id, user_id, exc)


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    chat = update.effective_chat
    user = update.effective_user
    if not (message and chat and user):
        return

    if await cache_message(chat.id, message.message_id):
        return

    if user.is_bot:
        return

    if await is_admin(chat, user.id, context):
        return

    try:
        aggressive = model_utils.predict_is_aggressive(message.text or "")
    except Exception as exc:  # pylint: disable=broad-except
        LOGGER.error("Prediction failed: chat_id=%s user_id=%s error=%s", chat.id, user.id, exc)
        return

    if not aggressive:
        return

    LOGGER.info("Aggressive message detected: chat_id=%s user_id=%s", chat.id, user.id)

    limit = await asyncio.to_thread(storage.get_warn_limit, chat.id)
    new_count = await asyncio.to_thread(storage.increment_warn, chat.id, user.id)

    username = format_username(user)
    if new_count >= limit:
        text = (
            f"{username}, предупреждение {new_count}/{limit} за агрессию. "
            "Лимит исчерпан, пользователь будет удалён из чата."
        )
    else:
        text = (
            f"{username}, предупреждение {new_count}/{limit} за агрессию. "
            "Пожалуйста, соблюдайте правила."
        )

    await enforce_rate_limit(chat.id)
    try:
        await message.reply_text(text)
    except TelegramError as exc:
        LOGGER.error("Failed to send warning: chat_id=%s user_id=%s error=%s", chat.id, user.id, exc)

    try:
        await message.delete()
    except TelegramError as exc:
        LOGGER.debug("Failed to delete message: chat_id=%s message_id=%s error=%s", chat.id, message.message_id, exc)

    if new_count >= limit:
        try:
            await chat.ban_member(user.id)
            LOGGER.info("User banned: chat_id=%s user_id=%s", chat.id, user.id)
            # Unban after a short delay to allow re-joining via invite if desired.
            context.application.create_task(_schedule_unban(chat.id, user.id, context))
        except TelegramError as exc:
            LOGGER.error("Failed to ban user: chat_id=%s user_id=%s error=%s", chat.id, user.id, exc)


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:  # noqa: D401
    LOGGER.exception("Unhandled exception: update=%s", update, exc_info=context.error)


def configure_logging(log_level: str) -> None:
    level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("moderation.log", encoding="utf-8"),
        ],
    )


async def main() -> None:
    global MODEL_PATH, VECTORIZER_PATH, LABEL_ENCODER_PATH

    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    MODEL_PATH = os.environ.get("MODEL_PATH")
    VECTORIZER_PATH = os.environ.get("VECTORIZER_PATH")
    LABEL_ENCODER_PATH = os.environ.get("LABEL_ENCODER_PATH")
    log_level = os.environ.get("LOG_LEVEL", "INFO")

    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN environment variable is required")
    if not MODEL_PATH or not VECTORIZER_PATH:
        raise RuntimeError("MODEL_PATH and VECTORIZER_PATH environment variables are required")

    configure_logging(log_level)

    storage.init_db()
    model_utils.load_artifacts(MODEL_PATH, VECTORIZER_PATH, LABEL_ENCODER_PATH)

    application = (
        Application.builder()
        .token(token)
        .rate_limiter(AIORateLimiter())
        .build()
    )

    application.add_handler(CommandHandler("start", handle_start))
    application.add_handler(CommandHandler("warns", handle_warns))
    application.add_handler(CommandHandler("resetwarns", handle_reset_warns))
    application.add_handler(CommandHandler("setthreshold", handle_set_threshold))
    application.add_handler(CommandHandler("status", handle_status))
    application.add_handler(
        MessageHandler(
            filters.ChatType.GROUPS & filters.TEXT & (~filters.COMMAND),
            handle_text,
        )
    )

    application.add_error_handler(on_error)

    await application.initialize()
    await application.start()
    LOGGER.info("Bot started successfully")
    try:
        await application.updater.start_polling()
        await application.updater.wait()
    finally:
        await application.stop()
        await application.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
